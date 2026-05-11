# GenBot

## Overview

This is a supervised learning project for the web game [Generals.io](https://generals.io/).

The project includes three main parts:

1. collecting and processing replay data from human players;
2. training an imitation-learning / behavior-cloning model;
3. using Selenium to automate gameplay in the browser.

## Project Structure

- `main.py`  
  Training script for the supervised learning model.

- `play.py`  
  Uses Selenium to automate gameplay in the browser.

- `getReplays.py`  
  Downloads game replay files.  
  By default, replay files are downloaded in `.gior` format and need to be deserialized into JSON format using `ReplayDeserializer.js`.

- `simulator.js`  
  Processes replay JSON files.  
  It converts files from `rawJson/` into training data that can be used directly by the model.  
  This file depends on `ReplaySimulationCore.js`.

- `replays/`  
  Stores replay data, including replay IDs, raw replay files, raw JSON files, and processed training data.

- `external_placeholders/`  
  Contains placeholder files for external dependencies written by other authors.  
  Each placeholder file includes a note about the original source URL.  
  To run the full project, copy the required files from the specified URLs into the main project folder.

## Data Pipeline

The expected workflow is:

1. Download replay files with `getReplays.py`.
2. Deserialize `.gior` replay files into JSON using `ReplayDeserializer.js`.
3. Process raw JSON replay files with `simulator.js`.
4. Train the supervised learning model with `main.py`.
5. Run automated gameplay with `play.py`.

## External Code Notice

Some dependency files are not included directly in this repository.

They are replaced with placeholder files because the original repositories did not provide clear license information. The placeholder files include references to the original source URLs.

To fully run this project, you may need to obtain those files from the referenced repositories yourself, subject to their original authors' terms and licenses.