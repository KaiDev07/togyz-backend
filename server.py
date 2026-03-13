from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os

# Инициализация FastAPI
app = FastAPI(title="Toguzqumalaq AI API", description="AlphaZero Model API")

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 0. ВАЛИДАЦИЯ ДАННЫХ (ФИШКА FASTAPI)
# ==========================================
class MoveRequest(BaseModel):
    board: List[List[int]]
    kazans: List[int]
    tuz: List[Optional[int]]
    player: int

# ==========================================
# 1. АРХИТЕКТУРА НЕЙРОСЕТИ
# ==========================================
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)

class ToguzZeroResNet(nn.Module):
    def __init__(self, num_res_blocks=5, num_channels=64):
        super().__init__()
        self.start_conv = nn.Conv1d(2, num_channels, kernel_size=3, padding=1)
        self.bn_start = nn.BatchNorm1d(num_channels)
        self.res_blocks = nn.ModuleList([ResBlock(num_channels) for _ in range(num_res_blocks)])

        self.policy_conv = nn.Conv1d(num_channels, 16, kernel_size=1)
        self.policy_bn = nn.BatchNorm1d(16)
        self.policy_fc = nn.Linear(16 * 18, 9)

        self.value_conv = nn.Conv1d(num_channels, 4, kernel_size=1)
        self.value_bn = nn.BatchNorm1d(4)
        self.value_fc1 = nn.Linear(4 * 18 + 2, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x, kazans):
        out = F.relu(self.bn_start(self.start_conv(x)))
        for block in self.res_blocks:
            out = block(out)
        p = F.relu(self.policy_bn(self.policy_conv(out)))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)
        v = F.relu(self.value_bn(self.value_conv(out)))
        v = v.view(v.size(0), -1)
        v = torch.cat([v, kazans], dim=1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v))
        return p, v

# ==========================================
# 2. ПРАВИЛА ИГРЫ
# ==========================================
def next_pos(side, index): return (1-side, 0) if index == 8 else (side, index+1)
def can_make_tuz(player, pit, tuz):
    opp = 1 - player
    if tuz[player] is not None or pit == 8: return False
    if tuz[opp] is not None and tuz[opp] == pit: return False
    return True

def make_move(player, pit, board, kazans, tuz):
    stones = board[player][pit]
    if stones == 0: return False
    if stones == 1:
        board[player][pit] = 0; s_dist = 1; side, idx = next_pos(player, pit)
    else:
        board[player][pit] = 1; s_dist = stones - 1; side, idx = next_pos(player, pit)

    l_side, l_idx = side, idx
    while s_dist > 0:
        if (side==1 and tuz[0]==idx): kazans[0]+=1
        elif (side==0 and tuz[1]==idx): kazans[1]+=1
        else: board[side][idx]+=1
        s_dist -= 1
        if s_dist > 0: side, idx = next_pos(side, idx); l_side, l_idx = side, idx

    opp = 1 - player
    if (l_side==1 and tuz[0]==l_idx) or (l_side==0 and tuz[1]==l_idx): return True
    if l_side == opp:
        cnt = board[l_side][l_idx]
        if cnt % 2 == 0:
            kazans[player] += cnt; board[l_side][l_idx] = 0
        elif cnt == 3 and can_make_tuz(player, l_idx, tuz):
            tuz[player] = l_idx; kazans[player] += 3; board[l_side][l_idx] = 0
    return True

def game_over(board, kazans):
    if kazans[0] >= 82 or kazans[1] >= 82: return True
    if all(x==0 for x in board[0]): kazans[1]+=sum(board[1]); board[1]=[0]*9; return True
    if all(x==0 for x in board[1]): kazans[0]+=sum(board[0]); board[0]=[0]*9; return True
    return False

def get_valid_moves(player, board):
    return [i for i in range(9) if board[player][i] > 0]

def encode_board(player, board, kazans, tuz, current_device='cpu'):
    opp = 1 - player
    fb = board[player] + board[opp]
    tm = np.zeros(18, dtype=np.float32)
    if tuz[player] is not None and 0<=tuz[player]<18: tm[tuz[player]] = 1.0
    if tuz[opp] is not None and 0<=tuz[opp]<18: tm[tuz[opp]] = -1.0

    x = torch.tensor(np.stack([fb, tm], axis=0), dtype=torch.float32).unsqueeze(0).to(current_device) / 20.0
    k = torch.tensor([kazans[player], kazans[opp]], dtype=torch.float32).unsqueeze(0).to(current_device) / 81.0
    return x, k

# ==========================================
# 3. MCTS ДЛЯ ПРОДАКШЕНА (БЕЗ ШУМА)
# ==========================================
class MCTSNode:
    def __init__(self, parent=None, prior=0):
        self.parent = parent
        self.children = {}
        self.visit_count = 0
        self.value_sum = 0
        self.prior = prior

    def is_leaf(self): return len(self.children) == 0
    def value(self): return 0 if self.visit_count == 0 else self.value_sum / self.visit_count

class MCTS:
    def __init__(self, model):
        self.model = model

    def search(self, board, kazans, tuz, player, simulations=400, current_device='cpu'):
        root = MCTSNode()
        self._expand(root, board, kazans, tuz, player, current_device)

        for _ in range(simulations):
            node = root
            s_board, s_kazans, s_tuz = [r[:] for r in board], kazans[:], tuz[:]
            s_player = player

            search_path = [node]
            while not node.is_leaf():
                move, node = self._select_child(node)
                make_move(s_player, move, s_board, s_kazans, s_tuz)
                s_player = 1 - s_player
                search_path.append(node)

            value = 0
            if not game_over(s_board, s_kazans):
                value = self._expand(node, s_board, s_kazans, s_tuz, s_player, current_device)
            else:
                if s_kazans[s_player] > s_kazans[1-s_player]: value = 1.0
                elif s_kazans[s_player] < s_kazans[1-s_player]: value = -1.0
                else: value = 0.0

            for node in reversed(search_path):
                node.value_sum += value
                node.visit_count += 1
                value = -value 

        counts = {m: node.visit_count for m, node in root.children.items()}
        return counts

    def _select_child(self, node):
        best_score = -float('inf')
        best_move = -1
        best_child = None
        for move, child in node.children.items():
            u = 2.0 * child.prior * math.sqrt(node.visit_count) / (1 + child.visit_count)
            score = -child.value() + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child
        return best_move, best_child

    def _expand(self, node, board, kazans, tuz, player, current_device):
        x, k = encode_board(player, board, kazans, tuz, current_device)
        with torch.no_grad():
            policy_logits, value = self.model(x, k)

        valid_moves = get_valid_moves(player, board)
        mask = torch.tensor([-float('inf')] * 9).to(current_device)
        mask[valid_moves] = 0
        probs = torch.softmax(policy_logits[0] + mask, dim=0).cpu().numpy()

        for move in valid_moves:
            node.children[move] = MCTSNode(parent=node, prior=probs[move])
        return value.item()

# ==========================================
# 4. ИНИЦИАЛИЗАЦИЯ СЕРВЕРА
# ==========================================
DEVICE = 'cpu'
MODEL_PATH = "toguz_rl_best.pth"

print("🔄 Загрузка модели...")
model = ToguzZeroResNet(num_res_blocks=5, num_channels=64).to(DEVICE)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("✅ Модель успешно загружена!")
else:
    print("⚠️ ФАЙЛ МОДЕЛИ НЕ НАЙДЕН! Положите toguz_rl_best.pth в папку.")

mcts = MCTS(model)

# ==========================================
# 5. API ЭНДПОИНТ (FASTAPI)
# ==========================================
@app.post('/get_ai_move')
def get_ai_move(req: MoveRequest):
    try:
        # Извлекаем данные из валидированного запроса
        board = req.board
        kazans = req.kazans
        tuz = req.tuz
        player = req.player
        
        counts = mcts.search(board, kazans, tuz, player, simulations=400, current_device=DEVICE)
        best_move = max(counts, key=counts.get)

        return {"move": int(best_move), "status": "success"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=5000)