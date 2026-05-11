import re
import time
import traceback
import numpy as np
import torch
from selenium import webdriver
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from main import ACTION_MAP_SIZE, MainNet_2, device, get_valid_moves


driver = webdriver.Chrome()
UID = 'Use your own user_id.'
driver.get(f'https://generals.io/?user_id={UID}')

model = MainNet_2()
model.load_state_dict(torch.load('./NoobTest_9/Epoch520.pth')['model_state_dict'])

MyID = "Use your own user name."
EnermyID = ""
MyStar = 0
EnermyStar = 0
t = 0

width = 23
height = 23


STATIC_CONTEXT = {
    "my_color": None,
    "enemy_color": None,
    "width": None,
    "height": None,
    "colors_pool": {'red', 'lightblue', 'green', 'teal', 'orange', 'pink', 'purple', 'maroon', 'lightbrown'}
}


def click_play():
    time.sleep(8)
    buttons = driver.find_elements(By.XPATH, "//button[text()='Exit']")
    if buttons:
        buttons[0].click()
    time.sleep(0.4)
    buttons = driver.find_elements(By.XPATH, "//span[text()='English']")
    if buttons:
        buttons[0].click()
    time.sleep(0.4)
    try:
        options_btn = driver.find_element(By.ID, "option-button")
        options_btn.click()
        time.sleep(0.5)
    except Exception:
        print("Error: Cannot find option-button.")

    graphics_tab = driver.find_element(By.XPATH, "//div[contains(text(), 'Graphics')]")
    graphics_tab.click()
    time.sleep(0.5)

    target_row_xpath = "//p[contains(text(), 'Use old graphics engine')]/ancestor::div[contains(@class, 'options-controls-row')]"
    target_row = driver.find_element(By.XPATH, target_row_xpath)
    driver.execute_script("arguments[0].scrollIntoView(true);", target_row)
    time.sleep(0.5)

    switch = target_row.find_element(By.CLASS_NAME, "switch")
    checkbox = target_row.find_element(By.TAG_NAME, "input")
    if not checkbox.is_selected():
        switch.click()
        print("Successfully changed to the old graphic engine.")
    else:
        print("Already using the old engine.")

    exit_options = driver.find_element(By.XPATH, "//button[text()='Exit']")
    exit_options.click()
    time.sleep(0.5)

    button_play = driver.find_element(By.XPATH, "//button[text()='PLAY']")
    button_play.click()
    time.sleep(1)

    button_1v1 = driver.find_element(By.XPATH, "//button[@class='inverted' and text()='1v1']")
    button_1v1.click()
    print("Start matching...")


def wait_game_start():
    global EnermyID, MyStar, EnermyStar
    table = WebDriverWait(driver, 1800).until(
        EC.presence_of_element_located(
            (By.XPATH, "//table[.//td[normalize-space()='Player']]")
        )
    )
    time.sleep(0.05)
    rows = table.find_elements(By.XPATH, ".//tr[position()>1]")
    for row in rows:
        cols = row.find_elements(By.TAG_NAME, "td")
        if len(cols) < 4:
            continue
        stars = len(cols[0].find_elements(
            By.XPATH, ".//span[contains(@style,'gold') and text()='★']"
        ))
        player = cols[1].text.strip()
        if player == MyID:
            MyStar = stars
        elif player:
            EnermyID = player
            EnermyStar = stars
    print(f"{MyID} vs {EnermyID}")


def get_board():
    rows = driver.find_elements(
        By.XPATH, "//table[.//td[normalize-space()='Player']]//tr[position()>1]"
    )
    my_land = my_army = 0
    enemy_land = enemy_army = 0
    for row in rows:
        cols = row.find_elements(By.TAG_NAME, "td")
        if len(cols) < 4:
            continue
        player = cols[1].text.strip()
        army = cols[2].text.strip()
        land = cols[3].text.strip()
        if player == MyID:
            my_land = int(land)
            my_army = int(army)
        elif player == EnermyID:
            enemy_land = int(land)
            enemy_army = int(army)
    return [my_land, my_army, enemy_land, enemy_army]


def fetch_map(driver, memory):
    global height, width
    try:
        WebDriverWait(driver, 0.5).until(
            EC.presence_of_element_located((By.CLASS_NAME, "game-map-table"))
        )
    except Exception:
        print(f"nananananananana {t}")
        return memory

    time.sleep(0.03)
    js_code = """
            let table = document.querySelector(".game-map-table");
            if (!table || !table.rows || table.rows.length === 0) {
                return null;
            }

            let rows = table.rows;
            let width = rows[0].cells.length;
            let height = rows.length;
            let data = [];

            for (let r = 0; r < height; r++) {
                let cells = rows[r].cells;
                for (let c = 0; c < width; c++) {
                    data.push({
                        cl: cells[c].className,
                        tx: cells[c].innerText
                    });
                }
            }
            return { width, height, cells: data };
        """
    raw_payload = driver.execute_script(js_code)
    if raw_payload is None:
        print(f"neinei {t}")
        return memory

    h, w = raw_payload['height'], raw_payload['width']
    height = h
    width = w
    cells = raw_payload['cells']

    curr = np.zeros((12, 23, 23), dtype=np.int32)
    curr[0, :h, :w] = 1

    if STATIC_CONTEXT["my_color"] is None:
        for cell in cells:
            if "general" in cell['cl'] and "fog" not in cell['cl']:
                classes = set(cell['cl'].split())
                found_color = classes.intersection(STATIC_CONTEXT["colors_pool"])
                if found_color:
                    STATIC_CONTEXT["my_color"] = list(found_color)[0]
                    break

    for i, cell in enumerate(cells):
        y, x = divmod(i, w)
        cl = cell['cl']
        tx = cell['tx']

        is_fog = "fog" in cl
        if not is_fog:
            curr[1, y, x] = 1
        else:
            if "obstacle" in cl:
                curr[7, y, x] = 1
            continue

        classes = set(cl.split())
        cell_color = list(classes.intersection(STATIC_CONTEXT["colors_pool"]))
        army = int(tx) if tx.isdigit() else 0

        if cell_color:
            color = cell_color[0]
            if color == STATIC_CONTEXT["my_color"]:
                curr[2, y, x] = 1
                curr[4, y, x] = army
            else:
                STATIC_CONTEXT["enemy_color"] = color
                curr[3, y, x] = 1
                curr[5, y, x] = army

        is_city = "city" in cl
        is_general = "general" in cl
        is_mountain = "mountain" in cl

        if is_mountain:
            curr[7, y, x] = 1
        elif is_city:
            if cell_color:
                curr[6, y, x] = 1
                if color == STATIC_CONTEXT["my_color"]:
                    curr[8, y, x] = 1
                else:
                    curr[9, y, x] = 1
            else:
                curr[7, y, x] = 1
        elif is_general:
            if cell_color[0] == STATIC_CONTEXT["my_color"]:
                curr[10, y, x] = 1
            else:
                curr[11, y, x] = 1
            curr[6, y, x] = 1

    fog_mask = (curr[1] == 0) & (curr[0] == 1)
    for layer in [3, 6, 7, 8, 9, 11]:
        curr[layer] = np.where(fog_mask, memory[layer], curr[layer])

    is_remembered_city = (memory[6] == 1) & fog_mask
    curr[7] = np.where(is_remembered_city, 0, curr[7])
    return curr


def wait_for_next_act(nick):
    global t
    if t % 2 == 0:
        while time.time() - nick <= 0.5:
            time.sleep(0.01)
        t += 1
        return

    def get_turn():
        txt = driver.find_element(By.ID, "turn-counter").text
        return int(re.search(r'\d+', txt).group())

    turn = get_turn()
    while turn < (t + 1) / 2:
        turn = get_turn()
        time.sleep(0.01)
    t += 1


def get_id():
    ids = np.zeros((50), dtype=np.int32)
    ids[t % 50] = 1
    return ids


def get_stat():
    return np.insert(get_board(), 0, t)


def click_cell(x, y):
    try:
        cell = driver.execute_script("""
            const table = document.querySelector(".game-map-table");
            return table?.rows[arguments[0]]?.cells[arguments[1]] ?? null;
        """, x, y)

        if cell is None:
            print(f"[click_cell] cell not found: ({x},{y})")
            return False

        ActionChains(driver).move_to_element(cell).click().perform()
        return True

    except Exception as e:
        print(f"[click_cell] failed ({x},{y}): {type(e).__name__}: {e}")
        return False


def click_none():
    try:
        ActionChains(driver).send_keys(Keys.SPACE).perform()
    except Exception:
        pass


def press_key(key):
    if key is None:
        return
    try:
        ActionChains(driver).send_keys(key.lower()).perform()
    except Exception:
        pass


def get_key_from_dir(direction):
    if direction == 0:
        return "D"
    if direction == 1:
        return "W"
    if direction == 2:
        return "A"
    if direction == 3:
        return "S"
    return None


def perform_act(action):
    x, y, direction, is50 = action
    print(f"{t}: ({x},{y}) {direction} {is50}")
    if x == 22 and y == 22 and direction == 3:
        return
    click_cell(x, y)
    if is50:
        press_key("Z")
    press_key(get_key_from_dir(direction))
    click_none()


def decode_action_index(action_idx):
    ch, rem = divmod(action_idx, ACTION_MAP_SIZE)
    x, y = divmod(rem, 23)
    is50, direction = divmod(ch, 4)
    return (x, y, direction, is50)


def calc_act(x_map, x_id, x_stat, hx):
    with torch.no_grad():
        out = model(x_map, x_id, x_stat, None)
        logits = out['action'].view(1, -1)
        valid_mask = get_valid_moves(x_map).view(1, -1)
        if not valid_mask.any():
            return (22, 22, 3, 0), out["hx"]
        masked_logits = logits.masked_fill(~valid_mask, float('-inf'))
        pred = masked_logits.argmax(dim=1).item()
        return decode_action_index(pred), out["hx"]

def game_end():
    buttons = driver.find_elements(By.XPATH, "//span[text()='Play Again']")
    if buttons:
        buttons[0].click()
        return True
    return False


def main():
    click_play()
    while True:
        global t
        t = 0
        wait_game_start()
        model.to(device)
        model.eval()
        memory = np.zeros((12, 23, 23), dtype=np.int32)
        hx = None
        time.sleep(5)
        while t < 22:
            nick = time.time()
            wait_for_next_act(nick)
        while not game_end():
            nick = time.time()
            x_id_tensor = torch.from_numpy(get_id()).float().unsqueeze(0).to(device)
            x_stat_tensor = torch.from_numpy(get_stat()).float().unsqueeze(0).to(device)
            raw_map = fetch_map(driver, memory)
            memory = raw_map
            x_map_tensor = torch.from_numpy(raw_map).float().unsqueeze(0).to(device)
            action, hx = calc_act(x_map_tensor, x_id_tensor, x_stat_tensor, hx)
            perform_act(action)
            if game_end(): continue
            wait_for_next_act(nick)
            time.sleep(0.02)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        input("press any key to quit.")
