\# Expense 8 Puzzle Search



\## Overview

This project solves the Expense 8 Puzzle using multiple uninformed and informed search algorithms. It supports BFS, DFS, UCS, DLS, IDS, Greedy Search, and A\* Search, and includes detailed trace logging for search analysis.



\## Features

\- Reads start and goal puzzle states from input files

\- Supports multiple search strategies:

&#x20; - BFS

&#x20; - DFS

&#x20; - UCS

&#x20; - DLS

&#x20; - IDS

&#x20; - Greedy Search

&#x20; - A\* Search

\- Uses weighted Manhattan distance as the heuristic

\- Tracks:

&#x20; - Nodes popped

&#x20; - Nodes expanded

&#x20; - Nodes generated

&#x20; - Maximum fringe size

\- Reconstructs and prints solution steps

\- Optional trace dump to a timestamped file



\## Technologies Used

\- Python

\- argparse

\- heapq

\- deque



\## How to Run

```bash

python expense\_8\_puzzle.py start.txt goal.txt





python expense\_8\_puzzle.py start.txt goal.txt bfs

python expense\_8\_puzzle.py start.txt goal.txt ucs

python expense\_8\_puzzle.py start.txt goal.txt greedy

python expense\_8\_puzzle.py start.txt goal.txt a\* -d

