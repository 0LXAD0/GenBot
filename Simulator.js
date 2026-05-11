/*
The processed file structure is organized as follows:

{
    game:
        [<map>, <map>, ......]
    player_0:
        [
            {
                view: <map>
                vec: []
                act: {
                    start: <int>
                    position: enum[0, 1, 2, 3]
                    is50: <bool>
                }
            }
        ]
    player_1:
        <same structure as player_0>
}

Where <map> has the following form:
    A 12 x 23 x 23 tensor, i.e. 12 maps of size 23 x 23.
    Each channel represents:
    0:  Mask map.
        The top-left height x width region is 1,
        and the remaining area is 0.
        A value of 0 indicates cells that do not exist
        in the current game.
    1:  Vision map.
        Cells visible to the current perspective are 1,
        otherwise 0.
        Note:
            From the 'game' perspective, all cells are visible.
            From the 'player[0]' perspective,
            only cells where map[turn] == 0 and their
            surrounding 8 neighboring cells are visible.
            From the 'player[1]' perspective,
            only cells where map[turn] == 1 and their
            surrounding 8 neighboring cells are visible.
    2:  Whether the tile belongs to our land.
        1 = yes, 0 = no.
        Note:
            From the 'game' perspective,
            "our side" refers to player 0.
            From the 'player[0]' perspective,
            only cells where map[turn] == 0 are 1.
            From the 'player[1]' perspective,
            only cells where map[turn] == 1 are 1.
    3:  Whether the tile belongs to enemy land.
        1 = yes, 0 = no.
        Note:
            From the 'game' perspective,
            "enemy side" refers to player 1.
            From the 'player[0]' perspective,
            only cells where map[turn] == 1 and visible
            are marked as 1.
            From the 'player[1]' perspective,
            only cells where map[turn] == 0 and visible
            are marked as 1.
    4:  Our army count (non-negative integer)
    5:  Enemy army count (non-negative integer)
    6:  Whether the tile is a city
    7:  Whether the tile is a mountain
    8:  Whether the tile is our city
    9:  Whether the tile is enemy city
    10: Whether the tile is our general
    11: Whether the tile is enemy general

Note:
    Cities are also mountains,
    but mountains are not necessarily cities.
*/


const fs = require('fs');
const path = require('path');
const msgpack = require('msgpack-lite');
const ReplaySimulationCore = require('./ReplaySimulationCore');


function simulate(id) {
    const filePath = path.join(__dirname, 'replays', 'rawJson', `${id}.json`);
    
    if (!fs.existsSync(filePath)) {
        console.error(`File no found: ${filePath}`);
        return;
    }

    const fileContent = fs.readFileSync(filePath, 'utf8');
    const gameplayData = JSON.parse(fileContent);
    const mountains = [...gameplayData['mountains']];
    const rawMoves = [...gameplayData[`moves`]];

    function processMoves(rawMoves) {
        const maxTurn = rawMoves.reduce((max, m) => Math.max(max, m.turn), 0);
        const length = maxTurn + 2;
        const moves = [
            Array.from({ length }, () => ({ start: -1, end: -1, is50: false })),
            Array.from({ length }, () => ({ start: -1, end: -1, is50: false }))
        ];
        for (const move of rawMoves) {
            const { index, turn, start, end, is50 } = move;
            if (moves[index]) {
                moves[index][turn] = { start, end, is50 };
            }
        }
        return moves;
    }
    const moves = processMoves(rawMoves);
    const sim = new ReplaySimulationCore(gameplayData);

    console.log(`Start simulating: ${id}`);

    const map = []   //-1: empty land, -2: mountain, 0: player[0], 1: player[1]; specifically, cities are marked as mountains rather than empty land
    const armies = []    //Number of armies belonging to the owner (always non-negative)
    const scores = []

    const width = sim.map.width;
    const height = sim.map.height;
    const generals = [...sim.generals];
    //console.log(`${generals}`);
    const cities = [...sim.cities];

    //sim.turn starts from 0 and increases by 1 at each step
    let blowblowblow = 0
    while (!sim.isOver()) {     
        map.push([...sim.map._map])
        armies.push([...sim.map._armies])
        scores.push([structuredClone(sim.scores)])
        sim.nextTurn();
        blowblowblow += 1;
        if (blowblowblow >= 10000) return
    }

    const finalResult = {
        game: [],
        player_0: [],
        player_1: []
    };

    // Initialize the "memory" of the two players: 12 layers x 529 (23*23)
    // The memory will be persistently stored: layers 0, 2, 3, 6, 7, 8, 9, 10, 11
    const playerMemories = [
        Array.from({ length: 12 }, () => new Array(529).fill(0)),
        Array.from({ length: 12 }, () => new Array(529).fill(0))
    ];

    // Note: since the map and armies arrays in the original code already store the state of each turn
    // We iterate through these snapshots to generate the target structure
    for (let t = 0; t < map.length; t++) {
        const currentTiles = map[t];
        const currentArmies = armies[t];

        // 1. Generate the Game perspective (global information, no memory used)
        finalResult.game.push(createMapChannels(-1, t, currentTiles, currentArmies, width, height, generals, cities, mountains));

        // 2. Generate the Player perspective (including vision restriction and memory)
        for (let pIdx = 0; pIdx < 2; pIdx++) {
            const playerView = createMapChannels(pIdx, t, currentTiles, currentArmies, width, height, generals, cities, mountains, playerMemories[pIdx]);
            
            // Get the action. If not processed for now, fill in the default structure
            let startPos = moves[pIdx][t][`start`]
            let direction = 3
            if (moves[pIdx][t][`end`] === startPos + 1) direction = 0
            else if (moves[pIdx][t][`end`] === startPos - 1) direction = 2
            else if (moves[pIdx][t][`end`] === startPos - width) direction = 1
            let is50Here = moves[pIdx][t][`is50`]
            let x = Math.floor(startPos / width)
            let y = startPos % width
            if (startPos === -1) {startPos = 528; direction = 3}
            else startPos = x * 23 + y
            const playerAct = {start: startPos, dir: direction, is50: is50Here};
            const viewVector =  new Array(55).fill(0)
            viewVector[t % 50] = 1
            viewVector[50] = t
            viewVector[51] = scores[t][0][pIdx].tiles
            viewVector[52] = scores[t][0][pIdx].total
            viewVector[53] = scores[t][0][1 - pIdx].tiles
            viewVector[54] = scores[t][0][1 - pIdx].total



            finalResult[`player_${pIdx}`].push({
                view: playerView,
                vec: viewVector,
                act: playerAct
            });
        }
    }

    /**
     * Core conversion function: generate a 12x23x23 structure
     */
    function createMapChannels(vIdx, turn, tiles, armyCounts, w, h, gens, cits, mountains, memory = null) {
        const channels = Array.from({ length: 12 }, () => new Array(529).fill(0));
        const isGlobal = vIdx === -1;
        const myID = isGlobal ? 0 : vIdx;
        const enemyID = isGlobal ? 1 : 1 - vIdx;

        // Calculate vision (from the player perspective: the 8 cells around our territory)
        const inSight = new Set();
        if (!isGlobal) {
            for (let i = 0; i < tiles.length; i++) {
                if (tiles[i] === myID) {
                    const r = Math.floor(i / w);
                    const c = i % w;
                    for (let dr = -1; dr <= 1; dr++) {
                        for (let dc = -1; dc <= 1; dc++) {
                            const nr = r + dr, nc = c + dc;
                            if (nr >= 0 && nr < h && nc >= 0 && nc < w) inSight.add(nr * w + nc);
                        }
                    }
                }
            }
        }

        for (let i = 0; i < 529; i++) {
            const r = Math.floor(i / 23);
            const c = i % 23;
            const tileIdx = r * w + c;
            const inMapBounds = r < h && c < w;

            // Layer 0: Mask (fixed logic)
            channels[0][i] = inMapBounds ? 1 : 0;

            if (!inMapBounds) continue;

            // Determine whether the current cell is visible
            const visible = isGlobal || inSight.has(tileIdx);
            
            // Layer 1: Vision map (real-time)
            channels[1][i] = visible ? 1 : 0;
            channels[7][i] = (mountains.includes(tileIdx)) ? 1 : 0;
            if (!visible && cits.includes(tileIdx) && (!(memory) || memory[3][i] === 0)) channels[7][i] = 1;

            if (visible) {
                // --- Update visible information in real time ---
                channels[2][i] = (tiles[tileIdx] === myID) ? 1 : 0;
                channels[3][i] = (tiles[tileIdx] === enemyID) ? 1 : 0;
                channels[4][i] = (tiles[tileIdx] === myID) ? armyCounts[tileIdx] : 0;
                channels[5][i] = (tiles[tileIdx] === enemyID) ? armyCounts[tileIdx] : 0;
                
                const isCity = cits.includes(tileIdx);
                channels[6][i] = isCity ? 1 : 0;
                channels[8][i] = (isCity && tiles[tileIdx] === myID) ? 1 : 0;
                channels[9][i] = (isCity && tiles[tileIdx] === enemyID) ? 1 : 0;
                channels[10][i] = (gens[myID] === tileIdx) ? 1 : 0;
                //console.log(`gens[${myID}] = ${gens[myID]}`)
                channels[11][i] = (gens[enemyID] === tileIdx) ? 1 : 0;

                if (isCity && channels[2][i] === 0 && channels[3][i] === 0) channels[7][i] = 1;

                // Update the player's persistent memory (except Layer 1, 4, 5)
                if (memory) {
                    [2, 3, 6, 7, 8, 9, 10, 11].forEach(ly => memory[ly][i] = channels[ly][i]);
                }
            } else if (memory) {
                // --- When not visible, restore information from memory (Layer 1, 4, 5 remain 0) ---
                [2, 3, 6, 8, 9, 10, 11].forEach(ly => channels[ly][i] = memory[ly][i]);
            }
        }
        return channels;
    }
    
    const dirPath = './replays/data';
    const savePath = path.join(dirPath, `${id}.msgpack`);
    //const data = JSON.stringify(finalResult, null, 2);
    // Serialize into a binary Buffer
    const buffer = msgpack.encode(finalResult);

    // Write to file (do not pass 'utf8')
    fs.writeFileSync(savePath, buffer);
    return;
}


function showMap(map) {
    let max_num = 0;
    for (let i = 0; i < 529; i++) {
        if (map[i] > max_num) max_num = map[i];
    }
    let output = "";
    for (let x = 0; x < 23; x++) {
        for (let y = 0; y < 23; y++) {
            let i = x * 23 + y;
            let val = map[i];
            
            let cellStr = "";
            if (val === 0) {
                cellStr = ".";
            } else if (val === 1 && max_num <= 1) {
                cellStr = "#";
            } else {
                cellStr = val.toString();
            }
            output += cellStr.padEnd(3, " ");
        }
        output += "\n";
    }
    console.log(output);
}


const files = fs.readdirSync('./replays/rawJson');

path_1 = './replays/data'
path_2 = './replays/valData'

const totalFiles = files.length;
let processedCount = 0;
let skippedCount = 0;

console.log(`Found ${totalFiles} files in total. Starting processing...`);


files.forEach((file) => {
    if ([path_1, path_2].some(dir => fs.existsSync(path.join(dir, `${file.replace('.json', '')}.json`)) || fs.existsSync(path.join(dir, `${file.replace('.json', '')}.msgpack`)))) return;
    try {
        simulate(file.replace('.json', ''));
        processedCount++;
    } catch (error) {
        console.error(`Processing failed: ${file}`, error.message);
    }
    if (processedCount % 50 === 0) {
        console.log(`Processed ${processedCount}/${totalFiles} files (${Math.round(processedCount/totalFiles*100)}%)`);
        }
    })


//simulate('Xon6WYjRV')