# Campus-Navigation-AI
This project uses a grid map of campus and A* in order to find an optimal path from any of the core buildings.  Then it uses Gemma3 to locally humanize the directions and describe the path relative to surrounding buildings. The goal is to replace confusing maps with a simple and easy to follow guide that sounds natural.

This project was written in pycharm using the ollama package, version 0.6.1

do ```pip install ollama``` if you want to use this

Additionally The model used, gemma3 must be downloaded

do ```ollama pull gemma3``` to use this model

This project uses AI locally, and with therefore benefit from a gpu with sufficient vram. 
