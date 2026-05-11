import requests
import json
import time
import os
import requests
from requests.adapters import HTTPAdapter
import urllib3
import os
import random

URL = 'https://generals.io/api' # Official Generals.io replay API endpoint

def load_playerID(pathPlayers = 'D:/VS Code/CCODE/GenBot/replays/id/playerID.json'):
    try:
        with open(pathPlayers, 'r', encoding='utf-8') as f:
            players = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        players = []
    return players

playerID = load_playerID()


# Get replay information by username
# (API limit: maximum 200 replays per request)
def get_id_from_user(username: str, count: int, offset: int):
    url = f"{URL}/replaysForUsername"
    params = {"u": username, "count": count, "offset": offset}
    response = requests.get(url, params=params)
    response.raise_for_status()
    return response.json()

# Fetch a large amount of replay information by username
def get_lots_of_id_from_user(username: str, count: int, offset: int):
    output = []
    n = (count - 1) // 200
    for k in range(n + 1):
        to_add = get_id_from_user(username, min(200, count - 200 * k), offset + 200 * k)
        output += to_add
        if not to_add: continue
        time.sleep(random.uniform(1, 4))
    return output

# Fetch recent replay information
# (API limit: maximum 200 replays per request)
# mode := enum[duel, ffa, 2v2]
def get_id_recent(count: int, offset: int, mode: str):
    url = f"{URL}/replays"
    params = {"count": count, "offset": offset, "1": mode}
    response = requests.get(url, params=params)
    response.raise_for_status()
    return response.json()

# Fetch a large amount of recent replay information
def get_lots_of_id_recent(count: int, offset: int, mode: str):
    output = []
    n = (count - 1) // 200
    for k in range(n + 1):
        print(f"Fetching game with counts: {k * 200 + offset}.")
        output += get_id_recent(min(200, count - 200 * k), offset + 200 * k, mode)
        time.sleep(0.1)
    return output

# Save replay IDs into local JSON storage
def save_id_list(id_list, path = 'D:/VS Code/CCODE/GenBot/replays/id/replayID.json'):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing_data = []
    existing_ids = {item['id'] for item in existing_data if 'id' in item}
    length_previous = len(existing_ids)
    for item in id_list:
        if 'id' in item and item['id'] not in existing_ids:
            existing_data.append(item)
            existing_ids.add(item['id'])
    length_now = len(existing_ids)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, ensure_ascii=False, indent=2)
    print(f"Replay IDs saved!")
    print(f"Item num: {length_previous} --> {length_now} ({length_now - length_previous} Items added.)")
    return existing_data


class SSLAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        import ssl
        kwargs['ssl_version'] = ssl.PROTOCOL_TLSv1_2
        kwargs['ciphers'] = 'DEFAULT@SECLEVEL=1'
        return super().init_poolmanager(*args, **kwargs)

def create_session():
    session = requests.Session()
    session.mount('https://', SSLAdapter())
    retry_strategy = urllib3.Retry(
        total=3,  # 总重试次数
        backoff_factor=1,  # 重试间隔
        status_forcelist=[500, 502, 503, 504],  # 需要重试的 HTTP 状态码
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    return session

# Download the corresponding replay .gior file for a specific replay ID
def get_replay(replay_id, save_path='D:/VS Code/CCODE/GenBot/replays/raw'):
    url = f"https://generalsio-replays-na.s3.amazonaws.com/{replay_id}.gior"
    os.makedirs(save_path, exist_ok=True)
    session = create_session()
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = session.get(url, timeout=30, headers=headers)
        if response.status_code == 200:
            file_path = os.path.join(save_path, f"{replay_id}.gior")
            with open(file_path, "wb") as f:
                f.write(response.content)
            return response.content
        else:
            print(f"Failed to download {replay_id}: HTTP {response.status_code}")
            return None
    finally:
        session.close()

# Batch download replay .gior files from replay ID list
def get_replay_from_list(filter, path = 'D:/VS Code/CCODE/GenBot/replays/id/replayID.json'):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            id_list = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        id_list = []
    for item in id_list:
        if filter(item):
            try:
                get_replay(item['id'])
                print(f"Successfully downloaded replay/{item['id']}.")
            except ():
                print(f"##### Failed to download replay/{item['id']}. #####")
            time.sleep(0.2)

# Replay ID list filter
# Default filter: allow all items
def filterNone(item):
    return True


# Filter 1v1 games involving high-rank players
def filterID90(item):
    flag = False
    for player in item['ranking']:
        if player['currentName'] in ['tishhsshh']:
            flag = True
    if item['started'] < 1748099628800: flag = False
    if item['type'] != '1v1': flag = False
    if item['turns'] < 25: flag = False
    return flag


# Extract players with >=90 stars from replay metadata
def get_nice_player_list(pathReplays = 'D:/VS Code/CCODE/GenBot/replays/id/replayID.json', pathPlayers = 'D:/VS Code/CCODE/GenBot/replays/id/playerID.json'):
    try:
        with open(pathReplays, 'r', encoding='utf-8') as f:
            id_list = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        id_list = []
    output = []
    for item in id_list:
        if item['type'] == '1v1':
            for player in item['ranking']:
                print(player)
                if player['stars'] and player['stars'] >= 90:
                    name = player['currentName']
                    if name not in output:
                        output.append(name)
    with open(pathPlayers, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    return output
    
def get_nice_player_replay(pathPlayers = 'D:/VS Code/CCODE/GenBot/replays/id/playerID.json'):
    try:
        with open(pathPlayers, 'r', encoding='utf-8') as f:
            nicePlayers = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        nicePlayers = []
    for player in nicePlayers:
        player = str(player)
        if player not in [  "restart my life", "shimatetsu", "Mithraaaa", "Hammer U",  "usidev*i"]:
            save_id_list(get_lots_of_id_from_user(player, 20000, 0))
    
#save_id_list(get_lots_of_id_recent(500000, 20000, 'duel'))

# get_nice_player_replay()

# get_replay_from_list(filterID90)
# save_id_list([{'id': 'eJi8z9AZz'}])
#get_replay('eJi8z9AZz')

# get_replay_from_list(filterNone)

#save_id_list(get_id_from_user('tishhsshh', 200, 0))

get_replay_from_list(filterID90)