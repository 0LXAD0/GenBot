// Original implementation reference:
// https://github.com/Matttaylor8910/generals-events/blob/master/functions/src/util/ReplayDeserializer.js

if (!fs.existsSync("./replays/rawJson")) {
    fs.mkdirSync("./replays/rawJson", { recursive: true });
}

const files = fs.readdirSync('./replays/raw');

files.forEach(file => {
    const replayId = path.basename(file, '.gior');
    const inputPath = path.join("./replays/raw", file);
    const outputPath = path.join("./replays/rawJson", `${replayId}.json`);
    
    const input = fs.readFileSync(inputPath);
    const replay = deserializeReplay(input);
    
    fs.writeFileSync(outputPath, JSON.stringify(replay, null, 2));
    console.log(`Successfully converted: ${replayId}.json`);
});

//fs.writeFileSync('./replays/rawJson/eJi8z9AZz.json', JSON.stringify(deserializeReplay(fs.readFileSync('./replays/raw/eJi8z9AZz.gior')), null, 2));