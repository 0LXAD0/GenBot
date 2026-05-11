import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import json
import msgpack
import os
import time
import random
import numpy as np

print(f"CUDA availability: {torch.cuda.is_available()}")
print(f"Current GPU count: {torch.cuda.device_count()}")
print(f"Current GPU index in use: {torch.cuda.current_device()}")
print(f"Current GPU name: {torch.cuda.get_device_name(0)}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOARD_SIZE = 23
ACTION_CHANNELS = 8
ACTION_MAP_SIZE = BOARD_SIZE * BOARD_SIZE
ACTION_SIZE = ACTION_CHANNELS * ACTION_MAP_SIZE
NULL_ACTION_INDICES = {
    3 * ACTION_MAP_SIZE + (ACTION_MAP_SIZE - 1),
    7 * ACTION_MAP_SIZE + (ACTION_MAP_SIZE - 1),
}

with open('./replays/id/playerID.json', 'rb') as f:
    playerID = json.load(f)

with open('./replays/id/replayID.json', 'rb') as f:
    replayID = json.load(f)

def convert_json_to_msgpack(src_dir = './replays/data', dst_dir = './replays/data', delete_json=True):
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)
    total_in = 0
    total_out = 0
    file_count = 0
    t0 = time.time()
    for fp in src_path.glob('*.json'):
        out_fp = dst_path / (fp.stem + '.msgpack')
        try:
            with open(fp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            with open(out_fp, 'wb') as f:
                msgpack.pack(data, f)
            in_size = os.path.getsize(fp)
            out_size = os.path.getsize(out_fp)
            total_in += in_size
            total_out += out_size
            file_count += 1
            print(f"[{file_count}] {fp.name} -> {out_fp.name} | "
                  f"{in_size/1024/1024:.2f}MB → {out_size/1024/1024:.2f}MB")
            if delete_json:
                os.remove(fp)
        except Exception as e:
            print(f"Failed: {fp.name} | {e}")
    t1 = time.time()
    time.sleep(0.05)
    print("\n===== Completed =====")
    print(f"File count: {file_count}")
    print(f"Total size: {total_in/1024/1024:.2f}MB → {total_out/1024/1024:.2f}MB")
    if total_in > 0:
        print(f"Compression ratio: {total_out / total_in:.2%}")
    print(f"Elapsed time: {t1 - t0:.2f}s")

def check_data_length():
    length = 0
    num = 0
    dataPath = Path('./replays/data')
    for fp in dataPath.glob('*.msgpack'):
        try:
            with open(fp, 'rb') as f:
                data = msgpack.unpack(f, raw=False)
            length += len(data['game'])
            num += 1
            print(f"Average length: {length} / {num}")
        except Exception as e:
            print(f"Failed: {fp.name} | {e}")
    print(f"Total length: {length}.")

# convert_json_to_msgpack()
# check_data_length()

class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels

        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding
        )
    def forward(self, x, h, c):
        # x: (B, C, H, W)
        # h, c: (B, hidden, H, W)
        combined = torch.cat([x, h], dim=1)  # (B, C+hidden, H, W)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
    def forward(self, x):
        return F.relu(x + self.conv(x))

class MainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(12, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(*[ResBlock(96) for _ in range(8)])
        self.fc1 = nn.Sequential(
            nn.Linear(50, 32),
            nn.ReLU(inplace=True)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(32 + 5, 32),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        self.convLSTM = ConvLSTMCell(64, 64)
        self.action_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, kernel_size=1)
        )
        self.predict_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1)
        )
    def forward(self, x_map, x_id, x_stat, hx=None):
        """
        x_map: (B, 12, 23, 23)
        x_id:  (B, 50)
        x_stat:(B, 5)
        hx: (h, c) each (B, 64, 23, 23)
        """
        B, _, H, W = x_map.shape
        x_map = self.conv1(x_map)          # (B, 96, 23, 23)
        x_map = self.conv2(x_map)          # (B, 96, 23, 23)
        x_id = self.fc1(x_id)              # (B, 32)
        x_global = self.fc2(torch.cat([x_id, x_stat], dim=-1))  # (B, 32)
        x_global = x_global.unsqueeze(-1).unsqueeze(-1)  # (B, 32, 1, 1)
        x_global = x_global.expand(-1, -1, H, W)         # (B, 32, 23, 23)
        x = torch.cat([x_map, x_global], dim=1)          # (B, 128, 23, 23)
        x = self.conv3(x)                               # (B, 64, 23, 23)
        if hx is None:
            h = torch.zeros(B, 64, H, W, device=x.device)
            c = torch.zeros(B, 64, H, W, device=x.device)
        else:
            h, c = hx
        h, c = self.convLSTM(x, h, c)                   # (B, 64, 23, 23)
        out = torch.cat([x, h], dim=1)                  # (B, 128, 23, 23)
        action = self.action_head(out)                  # (B, 8, 23, 23)
        predict = self.predict_head(out)                # (B, 2, 23, 23)
        return {
            'action': action,
            'predict': predict,
            'hx': (h, c)
        }
        
class MainNet_2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(12, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(*[ResBlock(192) for _ in range(12)])
        self.fc1 = nn.Sequential(
            nn.Linear(50, 32),
            nn.ReLU(inplace=True)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(32 + 5, 32),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(192, 64, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        self.convLSTM = ConvLSTMCell(64, 64)
        self.action_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 8, kernel_size=1)
        )
        self.predict_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1)
        )
    def forward(self, x_map, x_id, x_stat, hx=None):
        """
        x_map: (B, 12, 23, 23)
        x_id:  (B, 50)
        x_stat:(B, 5)
        hx: (h, c) each (B, 64, 23, 23)
        """
        B, _, H, W = x_map.shape
        x_map = self.conv1(x_map)          # (B, 160, 23, 23)
        x_id = self.fc1(x_id)              # (B, 32)
        x_global = self.fc2(torch.cat([x_id, x_stat], dim=-1))  # (B, 32)
        x_global = x_global.unsqueeze(-1).unsqueeze(-1)  # (B, 32, 1, 1)
        x_global = x_global.expand(-1, -1, H, W)         # (B, 32, 23, 23)
        x = torch.cat([x_map, x_global], dim=1)          # (B, 128, 23, 23)
        x = self.conv2(x)                               # (B, 192, 23, 23)
        x = self.conv3(x)                               # (B, 64, 23, 23)
        if hx is None:
            h = torch.zeros(B, 64, H, W, device=x.device)
            c = torch.zeros(B, 64, H, W, device=x.device)
        else:
            h, c = hx
        h, c = self.convLSTM(x, h, c)                   # (B, 64, 23, 23)
        out = torch.cat([x, h], dim=1)                  # (B, 128, 23, 23)
        action = self.action_head(out)                  # (B, 8, 23, 23)
        predict = self.predict_head(out)                # (B, 2, 23, 23)
        return {
            'action': action,
            'predict': predict,
            'hx': (h, c)
        }

def get_valid_moves(x_map):
    is_torch = torch.is_tensor(x_map)
    if is_torch:
        if x_map.dim() == 3:
            x_map = x_map.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        valid = torch.zeros(
            (x_map.shape[0], ACTION_CHANNELS, BOARD_SIZE, BOARD_SIZE),
            dtype=torch.bool,
            device=x_map.device
        )
    else:
        if x_map.ndim == 3:
            x_map = x_map[None, ...]
            squeeze = True
        else:
            squeeze = False
        valid = np.zeros((x_map.shape[0], ACTION_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)

    board = x_map[:, 0] != 0
    base = board & (x_map[:, 4] > 1)
    blocked = x_map[:, 7] == 1

    m = base[:, :, :-1] & board[:, :, 1:] & ~blocked[:, :, 1:]
    valid[:, 0, :, :-1] = m
    valid[:, 4, :, :-1] = m

    m = base[:, 1:, :] & board[:, :-1, :] & ~blocked[:, :-1, :]
    valid[:, 1, 1:, :] = m
    valid[:, 5, 1:, :] = m

    m = base[:, :, 1:] & board[:, :, :-1] & ~blocked[:, :, :-1]
    valid[:, 2, :, 1:] = m
    valid[:, 6, :, 1:] = m

    m = base[:, :-1, :] & board[:, 1:, :] & ~blocked[:, 1:, :]
    valid[:, 3, :-1, :] = m
    valid[:, 7, :-1, :] = m

    if squeeze:
        return valid[0]
    return valid


def build_target_index(action):
    if action is None:
        return 3 * ACTION_MAP_SIZE + (ACTION_MAP_SIZE - 1)
    ch = int(action['is50']) * 4 + action['dir']
    return ch * ACTION_MAP_SIZE + action['start']


def get_distribution_scale(valid_counts):
    return (valid_counts.to(torch.float32) / 50.0 + 1.0).pow(-0.7)


def softplus_margin_loss(margin, gamma=0.2, tor=0.2):
    return F.softplus((tor - margin) / gamma)


def margin_cross_entropy_from_probs(target_prob, margin_scale=3.0):
    scaled = margin_scale * target_prob
    denom = 1.0 + (margin_scale - 1.0) * target_prob
    return -(torch.log(scaled.clamp_min(1e-12)) - torch.log(denom.clamp_min(1e-12)))



def random_rf(raw):
    first_grid = np.array(raw['game'][0][0]).reshape(23, 23)
    coords = np.argwhere(first_grid == 1)
    if coords.size == 0:
        return raw     
    height = coords[:, 0].max() + 1
    width = coords[:, 1].max() + 1
    k = random.randint(0, 3)
    do_flip = random.choice([True, False])
    k = 2
    do_flip = False
    map = [-1] * 529
    for i in range(529):
        x = i // 23
        y = i % 23
        if x < height and y < width:
            if k == 0:
                nx, ny = x, y
            elif k == 1:
                nx, ny = width - 1 - y, x
            elif k == 2:
                nx, ny = height - 1 - x, width - 1 - y
            else:
                nx, ny = y, height - 1 - x
            if do_flip:
                ny = width - 1 - ny
            map[i] = nx * 23 + ny
    def transform_dir(d, k, flip):
        d = (d + k) % 4
        if flip:
            if d == 0: d = 2
            elif d == 2: d = 0
        return int(d)
    def transform_flat_array(flat_list):
        new_arr = [0] * 529
        for i in range(529):
            if map[i] != -1:
                new_arr[map[i]] = flat_list[i]
        return new_arr
    
    for a in range(len(raw['game'])):
        for b in range(12):
            raw['game'][a][b] = transform_flat_array(raw['game'][a][b])

    for p_key in ['player_0', 'player_1']:
        for step in raw[p_key]:
            for b in range(12):
                step['view'][b] = transform_flat_array(step['view'][b])
            old_start = step['act']['start']
            step['act']['start'] = map[old_start]
            step['act']['dir'] = transform_dir(step['act']['dir'], k, do_flip)
    return raw

def get_valid_player(dataPath=Path('./replays/data'), valDataPath=Path('./replays/valData'), outputPath=Path('./replays/id/validPlayersID.json')):
    validPlayers = {}
    files = list(dataPath.glob("*.msgpack")) + list(valDataPath.glob("*.msgpack"))
    replayMap = {x['id']: x for x in replayID}
    for fp in files:
        id = fp.stem
        if id in validPlayers:
            continue
        item = replayMap.get(id)
        if item is None:
            continue
        players = [
            item['ranking'][0]['currentName'],
            item['ranking'][1]['currentName']
        ]
        valid = [i for i, name in enumerate(players) if name in playerID]
        if valid:
            validPlayers[id] = valid
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    with open(outputPath, "w", encoding="utf-8") as f:
        json.dump(validPlayers, f, ensure_ascii=False, indent=2)
    return validPlayers

class ReplaySamplePool:
    def __init__(self, path=Path('./replays/data'), validPlayerPath=Path('./replays/id/validPlayersID.json')):     
        self.path = path
        with open(validPlayerPath, "r", encoding="utf-8") as f:
            self.validPlayers = json.load(f)
        self.files = [
            fp for fp in self.path.glob("*.msgpack")
            if fp.stem in self.validPlayers and self.validPlayers[fp.stem]
        ]
        self.fileMap = {fp.stem: fp for fp in self.files}
        self.sampleDataNames = []
        self.sampleDatas = {}

    def brand_new_samples(self, size=32):
        size = min(size, len(self.files))
        self.sampleDataNames = [fp.stem for fp in random.sample(self.files, size)]
        return self.sampleDataNames

    def update_samples(self, size=1):
        if not self.sampleDataNames or size >= len(self.sampleDataNames):
            return self.brand_new_samples(max(size, len(self.sampleDataNames)))
        keep = self.sampleDataNames[size:]
        candidates = [fp.stem for fp in self.files if fp.stem not in keep]
        add_size = min(size, len(candidates))
        self.sampleDataNames = keep + random.sample(candidates, add_size)
        return self.sampleDataNames

    def extract_data(self, id):
        fp = self.fileMap.get(id)
        if fp is None: return []
        pid = random.choice(self.validPlayers[id])
        with open(fp, "rb") as f:
            raw = msgpack.unpack(f, raw=False)
            # raw = random_rf(raw)
        seq = []
        length = len(raw['game'])
        for t in range(0, length):      #这里不做截断，train的时候再决定
            pdata = raw[f"player_{pid}"][t]
            x_map = torch.tensor(pdata['view'], dtype=torch.float32).view(12, 23, 23)
            vec = pdata['vec']
            x_id = torch.tensor(vec[:50], dtype=torch.float32)
            x_stat = torch.tensor(vec[50:55], dtype=torch.float32)
            target_index = build_target_index(pdata['act'])
            seq.append((x_map, x_id, x_stat, target_index))
        return seq
    
    def extract_datas(self):
        current = set(self.sampleDataNames)
        self.sampleDatas = {
            id: data for id, data in self.sampleDatas.items()
            if id in current
        }
        for id in self.sampleDataNames:
            if id not in self.sampleDatas:
                seq = self.extract_data(id)
                if seq:
                    self.sampleDatas[id] = seq

        return self.sampleDatas

class CloneTrainer():
    def __init__(self, model, optimizer, savePath):
        self.pool = ReplaySamplePool()
        self.lossList = []
        self.accList = []
        self.model = model
        self.optimizer = optimizer
        self.savePath = savePath
        self.lastStats = None
        self.validMoveBins = {
            "2-10": 0,
            "11-20": 0,
            "21-50": 0,
            "51-100": 0,
            "101-200": 0,
            "201-500": 0,
            "501+": 0,
        }
        self.targetValidCount = 0
        self.targetInvalidCount = 0

    def calcTrend(self):
        output = []
        for alist in [self.lossList, self.accList]:
            length = len(alist)
            n = min(length, 30)
            m = length - n

            ex = (m + length - 1) / 2
            ey = sum(alist[m:]) / n

            sxx = sum((i - ex) ** 2 for i in range(m, length))
            sxy = sum((i - ex) * (alist[i] - ey) for i in range(m, length))
            syy = sum((alist[i] - ey) ** 2 for i in range(m, length))

            slope = sxy / sxx if sxx != 0 else 0.0
            mse = max(0, (syy - slope * sxy) / (n - 2)) if n > 2 else 0.0
            x_now = ey + slope * (length - 1 - ex)

            output.append((slope, mse, x_now))

        return output

    def targetIsNull(self, target_index):
        return int(target_index) in NULL_ACTION_INDICES

    def _update_valid_move_stats(self, valid_counts, target_valid_mask):
        for n in valid_counts.tolist():
            if n <= 10:
                self.validMoveBins["2-10"] += 1
            elif n <= 20:
                self.validMoveBins["11-20"] += 1
            elif n <= 50:
                self.validMoveBins["21-50"] += 1
            elif n <= 100:
                self.validMoveBins["51-100"] += 1
            elif n <= 200:
                self.validMoveBins["101-200"] += 1
            elif n <= 500:
                self.validMoveBins["201-500"] += 1
            else:
                self.validMoveBins["501+"] += 1
        self.targetValidCount += int(target_valid_mask.sum().item())
        self.targetInvalidCount += int((~target_valid_mask).sum().item())

    def _summarize_valid_move_stats(self):
        total = self.targetValidCount + self.targetInvalidCount
        if total == 0:
            return "n_dist: empty, target_in_valid: N/A"
        parts = [
            f"{key}={100 * value / total:.1f}%"
            for key, value in self.validMoveBins.items()
            if value > 0
        ]
        target_ratio = 100 * self.targetValidCount / total
        return f"n_dist: {', '.join(parts)} | target_in_valid: {target_ratio:.2f}%"

    def _get_candidate_ids(self):
        return [
            id for id in self.pool.sampleDataNames
            if id in self.pool.sampleDatas and len(self.pool.sampleDatas[id]) > 0
        ]

    def _collect_training_samples(self, replaysNum, stepsEachReplay, startTurn):
        samples = []
        candidates = self._get_candidate_ids()
        if len(candidates) == 0:
            return None

        replay_k = min(replaysNum, len(candidates))
        chosen_ids = random.sample(candidates, replay_k)

        for id in chosen_ids:
            seq = self.pool.sampleDatas.get(id, [])
            eligible = [
                item for t, item in enumerate(seq)
                if t >= startTurn and not self.targetIsNull(item[3])
            ]
            if len(eligible) == 0:
                continue
            step_k = min(stepsEachReplay, len(eligible))
            samples.extend(random.sample(eligible, step_k))

        return samples if samples else None

    def _build_batch(self, samples):
        x_map_batch = torch.stack([x[0] for x in samples]).to(device)
        x_id_batch = torch.stack([x[1] for x in samples]).to(device)
        x_stat_batch = torch.stack([x[2] for x in samples]).to(device)
        target_batch = torch.tensor([x[3] for x in samples], dtype=torch.long, device=device)
        return x_map_batch, x_id_batch, x_stat_batch, target_batch

    def _compute_loss(self, logits, target_batch, valid_mask, loss_cfg):
        probs = F.softmax(logits, dim=1)
        batch_idx = torch.arange(logits.shape[0], device=logits.device)
        target_probs = probs[batch_idx, target_batch]
        target_valid_mask = valid_mask[batch_idx, target_batch]
        valid_counts = valid_mask.sum(dim=1)

        legal_probs = (probs * valid_mask.to(probs.dtype)).sum(dim=1).clamp_min(1e-12)
        selected_probs = torch.where(
            target_valid_mask,
            target_probs / legal_probs,
            target_probs
        ).clamp_min(1e-12)

        masked_logits = logits.masked_fill(~valid_mask, float('-inf'))
        legal_competitor = masked_logits.scatter(
            1,
            target_batch.unsqueeze(1),
            float('-inf')
        ).max(dim=1).values

        top2_values = torch.topk(logits, k=2, dim=1).values
        target_logits = logits[batch_idx, target_batch]
        full_competitor = torch.where(
            top2_values[:, 0] == target_logits,
            top2_values[:, 1],
            top2_values[:, 0]
        )

        competitor = torch.where(target_valid_mask, legal_competitor, full_competitor)
        competitor = torch.where(torch.isfinite(competitor), competitor, target_logits)
        margin = target_logits - competitor

        q_term = loss_cfg['a'] * (1.0 - legal_probs) * target_valid_mask.to(probs.dtype)
        c_n = get_distribution_scale(valid_counts.clamp_min(1))
        margin_term = loss_cfg['b'] * softplus_margin_loss(
            margin,
            gamma=loss_cfg['gamma'],
            tor=loss_cfg['tor']
        )
        ce_term = margin_cross_entropy_from_probs(selected_probs, margin_scale=loss_cfg['M'])
        loss = (q_term + c_n * (margin_term + ce_term)).mean()

        return loss, valid_counts, target_valid_mask, masked_logits

    def trainWithoutLSTM(self, replaysNum=32, stepsEachReplay=32, startTurn=23):
        samples = self._collect_training_samples(replaysNum, stepsEachReplay, startTurn)
        if samples is None:
            self.lastStats = None
            return None

        x_map_batch, x_id_batch, x_stat_batch, target_batch = self._build_batch(samples)

        self.optimizer.zero_grad()
        self.model.train()

        out = self.model(
            x_map_batch,
            x_id_batch,
            x_stat_batch,
            None
        )

        logits = out['action'].view(len(samples), -1)
        valid_mask = get_valid_moves(x_map_batch).view(len(samples), -1)
        loss_cfg = {
            "a": 3,
            "b": 1,
            "M": 2.0,
            "gamma": 0.2,
            "tor": 0.05,
        }
        loss, valid_counts, target_valid_mask, masked_logits = self._compute_loss(
            logits, target_batch, valid_mask, loss_cfg
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        pred = masked_logits.argmax(dim=1)
        gt = target_batch

        hit_count = (pred == gt).sum().item()
        valid_count = len(samples)
        act_count = (valid_counts > 0).sum().item()
        self._update_valid_move_stats(valid_counts, target_valid_mask)

        loss_value = loss.item()
        acc = hit_count / valid_count if valid_count > 0 else 0.0
        act_rate = act_count / valid_count if valid_count > 0 else 0.0
        target_valid_rate = target_valid_mask.to(torch.float32).mean().item()
        avg_valid_moves = valid_counts.to(torch.float32).mean().item()

        self.lossList.append(loss_value)
        self.accList.append(acc)

        self.lastStats = {
            "loss": loss_value,
            "acc": acc,
            "hit_count": hit_count,
            "valid_count": valid_count,
            "act_count": act_count,
            "act_rate": act_rate,
            "target_valid_rate": target_valid_rate,
            "avg_valid_moves": avg_valid_moves,
            "valid_move_summary": self._summarize_valid_move_stats(),
        }

        return self.lastStats
    
    def printStats(self, epoch):
        if self.lastStats is None:
            print(f"Epoch {epoch}, no valid samples.")
            return
        (slope_loss, mse_loss, now_loss), (slope_acc, mse_acc, now_acc) = self.calcTrend()
        print(
            f"Epoch {epoch}, "
            f"Loss: {self.lastStats['loss']:.4f} "
            f"({now_loss:.4f} ± {(mse_loss) ** 0.5:.4f}), "
            f"slope = {10 * slope_loss:.6f} / 10 epochs; "
            f"Acc: {100 * self.lastStats['acc']:.2f}% "
            f"({100 * now_acc:.2f}% ± {100 * (mse_acc) ** 0.5:.2f}%), "
            f"slope = {1000 * slope_acc:.4f}% / 10 epochs. "
        )

    def save(self, epoch):
        if self.lastStats is None:
            return
        Path(self.savePath).mkdir(parents=True, exist_ok=True)
        save_path = Path(self.savePath) / f"Epoch{epoch + 1}.pth"
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': self.lastStats['loss'],
        }, save_path)
        print(f"Checkpoint saved to {save_path}")

def clone_loop(model, optimizer, savePath="./NoobTest_9", epochs=10000, pool_size = 128, update_size = 2, batch_size = 24, stepsEachReplay = 16, startTurn=23):
    model.to(device)
    trainer = CloneTrainer(model, optimizer, savePath)
    trainer.pool.brand_new_samples(pool_size)
    for epoch in range(epochs):
        trainer.pool.update_samples(update_size)
        trainer.pool.extract_datas()
        stats = trainer.trainWithoutLSTM(
            replaysNum=batch_size, 
            stepsEachReplay=stepsEachReplay,
            startTurn=startTurn
        )
        if stats is None:
            continue
        trainer.printStats(epoch)
        if (epoch + 1) % 10 == 0:
            trainer.save(epoch)

def play_id(id, player_id, model):
    model.eval()
    model.to(device)
    with open(f'./replays/valData/{id}.msgpack', 'rb') as f:
        raw = msgpack.unpack(f, raw=False)
    length = len(raw['game'])
    hx = None 
    print(f"Starting replay {id} for player {player_id}...")
    with torch.no_grad():
        for t in range(length):
            pdata = raw[f"player_{player_id}"][t]
            x_map = torch.tensor(pdata['view'], dtype=torch.float32).view(1, 12, 23, 23).to(device)
            vec = pdata['vec']
            x_id = torch.tensor(vec[:50], dtype=torch.float32).unsqueeze(0).to(device)
            x_stat = torch.tensor(vec[50:55], dtype=torch.float32).unsqueeze(0).to(device)
            out = model(x_map, x_id, x_stat, hx)
            hx = out['hx']
            logits = out['action'].view(1, -1)
            pred = logits.argmax(dim=1).item()
            ch = pred // (23 * 23)
            rem = pred % (23 * 23)
            r = rem // 23
            c = rem % 23
            is50 = ch // 4
            direction = ch % 4
            if direction == 0: dir = "Right"
            elif direction == 1: dir = "Up"
            elif direction == 2: dir = "Left"
            else: dir = "Down"
            if is50: i5 = " with Z"
            else: i5 = ""
            print(f"Step {t}: ({r}, {c}), {dir}{i5})")

if __name__ == "__main__":
    model = MainNet_2()
    model.load_state_dict(torch.load('./NoobTest_9/Epoch520.pth')['model_state_dict'])
    optimizer = torch.optim.Adam(model.parameters(), lr = 5e-5)

    play_id('_Jje30fD0', 0, model)

    #clone_loop(model, optimizer)
