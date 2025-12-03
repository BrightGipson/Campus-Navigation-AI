from collections import deque
import heapq
from ollama import chat
import json

def a_star_with_intersections(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    sr, sc = start
    gr, gc = goal

    # sanity checks
    if not (0 <= sr < rows and 0 <= sc < cols):
        return [], [], set()
    if not (0 <= gr < rows and 0 <= gc < cols):
        return [], [], set()
    if grid[sr][sc] != 0 or grid[gr][gc] != 0:
        return [], [], set()

    def heuristic(a, b):
        (r1, c1), (r2, c2) = a, b
        return abs(r1 - r2) + abs(c1 - c2)

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start, goal), start))

    g_score = {start: 0}
    came_from = {}
    closed = set()

    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-directional

    while open_heap:
        f, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)

        if current == goal:
            # reconstruct path
            path = []
            node = current
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start)
            path.reverse()

            # once we have the path, analyze intersections
            passages, unique_pairs = find_passages_between_obstacles(grid, path)
            return path, passages, unique_pairs

        cr, cc = current
        current_g = g_score[current]

        for dr, dc in moves:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] != 0:
                continue  # must stay on 0s

            neighbor = (nr, nc)
            tentative_g = current_g + 1

            if neighbor in g_score and tentative_g >= g_score[neighbor]:
                continue

            came_from[neighbor] = current
            g_score[neighbor] = tentative_g
            f_neighbor = tentative_g + heuristic(neighbor, goal)
            heapq.heappush(open_heap, (f_neighbor, neighbor))

    # no path
    return [], [], set()

from ollama import chat
import json

def path_to_segments(path):
    if len(path) < 2:
        return []

    segments = []
    cur_dir = None
    count = 0
    prev_r, prev_c = path[0]

    for r, c in path[1:]:
        dr = r - prev_r
        dc = c - prev_c

        if dr == -1 and dc == 0:
            step_dir = "north"
        elif dr == 1 and dc == 0:
            step_dir = "south"
        elif dr == 0 and dc == 1:
            step_dir = "east"
        elif dr == 0 and dc == -1:
            step_dir = "west"
        else:
            # Shouldn't happen in 4-connected grid; skip or handle separately
            step_dir = None

        if step_dir is not None:
            if step_dir == cur_dir:
                count += 1
            else:
                if cur_dir is not None:
                    segments.append({"direction": cur_dir, "steps": count})
                cur_dir = step_dir
                count = 1

        prev_r, prev_c = r, c

    if cur_dir is not None:
        segments.append({"direction": cur_dir, "steps": count})

    return segments

def describe_path_with_gemma_ollama(
    path,
    passages,
    location_names,
    building_landmarks,
    start_building_id: int,
    goal_building_id: int,
    model_name: str = "gemma3",
    stream: bool = True,
) -> str:

    start_name = location_names.get(start_building_id, f"Building {start_building_id}")
    goal_name  = location_names.get(goal_building_id,  f"Building {goal_building_id}")

    # 1) Turn path into direction segments
    segments = path_to_segments(path)
    segments_text_lines = [
        f"{i+1}. {seg['direction']} for {seg['steps']} steps"
        for i, seg in enumerate(segments)
    ]
    segments_text = "\n".join(segments_text_lines) if segments_text_lines else "None."

    # 2) Summarize passages between buildings
    crossings_lines = []
    for p in passages:
        a = p["obstacle_a"]
        b = p["obstacle_b"]
        name_a = location_names.get(a, f"Building {a}")
        name_b = location_names.get(b, f"Building {b}")
        pos = p["pos"]
        orientation = p["orientation"]
        crossings_lines.append(
            f"- Between {name_a} (#{a}) and {name_b} (#{b}), orientation: {orientation}, at internal grid cell {pos}."
        )
    crossings_text = "\n".join(crossings_lines) if crossings_lines else "None."

    # 3) Landmarks text
    landmark_lines = []
    for bid, name in location_names.items():
        landmarks = building_landmarks.get(bid, [])
        if landmarks:
            landmark_lines.append(
                f"- {name} (#{bid}): " + "; ".join(landmarks)
            )
        else:
            landmark_lines.append(f"- {name} (#{bid}): (no extra landmark info)")
    landmarks_text = "\n".join(landmark_lines)

    # Optional: raw path (internal)
    path_text = ", ".join(f"({r},{c})" for (r, c) in path)

    user_prompt = f"""
You are helping give walking directions on a campus map.

You are given:
- A walking path represented as a sequence of internal grid cells.
- A list of buildings with numeric IDs and names.
- Landmarks for each building.
- A list of where the path passes between two different buildings.
- The starting building and the ending building for this walk.
- A list of already-computed movement segments with exact cardinal directions.

START building: {start_name} (#{start_building_id})
END building: {goal_name} (#{goal_building_id})

Movement segments (these are correct and MUST NOT be changed):
{segments_text}

Instructions for your answer:
- Use those movement segments exactly; do not flip or change directions.
- Describe them in simple sentences, e.g. "Walk north for a short distance between Stevenson and Ives", etc.
- Prefer cardinal directions like "north", "south", "east", "west".
- ALWAYS describe what two buildings you are passing between
- Mention the start and end by their building names in the directions.
- Do NOT talk about grids, coordinates, or cell indices in the final answer.
- DO NOT say steps, ever
- Do NOT include JSON or code.
- Keep the directions concise and in the correct order, following the segments above, use new lines.

You can treat the path order as the route from start to finish.

### Building names (id -> name)
{json.dumps(location_names, indent=2)}

### Landmarks per building
{landmarks_text}

### Internal path cells in order (row, col)  (for your reference only)
{path_text}

### Internal list of where the path is between two different buildings  (for your reference only)
{crossings_text}

Now, using this information, output step-by-step walking directions that a student could follow.
    """.strip()

    messages = [
        {
            "role": "system",
            "content": "You convert path and building information into simple, human walking directions. Do not change the given movement directions.",
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    if stream:
        full_text = []
        stream_iter = chat(
            model=model_name,
            messages=messages,
            stream=True,
        )
        for chunk in stream_iter:
            content = chunk["message"]["content"]
            print(content, end="", flush=True)
            full_text.append(content)
        print()
        return "".join(full_text)
    else:
        resp = chat(
            model=model_name,
            messages=messages,
            stream=False,
        )
        return resp["message"]["content"]

def describe_building_with_gemma(
    building_id: int,
    location_names: dict[int, str],
    building_landmarks: dict[int, list[str]],
    model_name: str = "gemma3",
    stream: bool = True,
) -> str:


    if building_id not in location_names:
        raise ValueError(f"Unknown building id: {building_id}")

    name = location_names[building_id]
    landmarks = building_landmarks.get(building_id, [])
    landmarks_text = "; ".join(landmarks) if landmarks else "No specific landmarks."

    user_prompt = f"""
You are describing a single campus building.

Building:
- ID: {building_id}
- Name: {name}

Landmarks and hints about this building:
- {landmarks_text}

Task:
- Write a short visual description of what this building looks like.
- Focus on appearance: size, shape, materials, and overall vibe.
- You may only infer when necessary, try not to add any details that arent in the list of landmarks.
- Do not mention grids, maps, or coordinates.
- Do not output JSON or code, just a brief paragraph or two.
    """.strip()

    messages = [
        {
            "role": "system",
            "content": "You describe campus buildings briefly, and neutrally. Focus on look over other details.",
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    if stream:
        full_text = []
        stream_iter = chat(
            model=model_name,
            messages=messages,
            stream=True,
        )
        for chunk in stream_iter:
            content = chunk["message"]["content"]
            print(content, end="", flush=True)
            full_text.append(content)
        print()
        return "".join(full_text)
    else:
        resp = chat(
            model=model_name,
            messages=messages,
            stream=False,
        )
        return resp["message"]["content"]

def find_passages_between_obstacles(grid, path):
    rows, cols = len(grid), len(grid[0])
    passages = []
    unique_pairs = set()

    for idx, (r, c) in enumerate(path):
        # neighbor values (default to 0 if out of bounds)
        up    = grid[r-1][c] if r-1 >= 0       else 0
        down  = grid[r+1][c] if r+1 < rows     else 0
        left  = grid[r][c-1] if c-1 >= 0       else 0
        right = grid[r][c+1] if c+1 < cols     else 0

        # horizontal passage: left & right both non-zero and different
        if left != 0 and right != 0 and left != right:
            pair = tuple(sorted((left, right)))
            if pair not in unique_pairs:
                unique_pairs.add(pair)
                passages.append({
                    "index": idx,
                    "pos": (r, c),
                    "orientation": "horizontal",
                    "obstacle_a": left,
                    "obstacle_b": right
                })

        # vertical passage: up & down both non-zero and different
        if up != 0 and down != 0 and up != down:
            pair = tuple(sorted((up, down)))
            if pair not in unique_pairs:
                unique_pairs.add(pair)
                passages.append({
                    "index": idx,
                    "pos": (r, c),
                    "orientation": "vertical",
                    "obstacle_a": up,
                    "obstacle_b": down
                })

    return passages, unique_pairs


def main():
    # 0 = free, non-zero = obstacles (buildings/regions)
    grid = [
        [1, 1, 1, 0, 2, 2, 2, 1, 1, 1, 2, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 2, 2, 2, 1, 1, 1, 2, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 2, 2, 2, 1, 1, 1, 2, 0, 0, 0, 0, 0],
        [3, 3, 3, 0, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0],
        [1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 3, 0, 7, 7, 7, 7, 7, 7, 0, 8, 8, 8, 8, 0],
        [1, 1, 3, 0, 7, 1, 1, 1, 1, 7, 0, 8, 1, 1, 8, 0],
        [1, 1, 3, 0, 7, 1, 1, 1, 1, 7, 0, 8, 8, 8, 8, 0],
        [1, 1, 3, 0, 6, 1, 1, 1, 1, 6, 0, 0, 0, 0, 0, 0],
        [1, 1, 3, 0, 6, 1, 1, 1, 1, 6, 0, 9, 9, 9, 9, 9],
        [1, 1, 3, 0, 6, 6, 6, 6, 6, 6, 0, 9, 9, 9, 9, 9],
        [3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 5, 5, 5, 5, 5, 0, 11, 0, 10, 10, 10, 10],
        [4, 4, 4, 0, 5, 1, 1, 1, 5, 0, 11, 0, 10, 10, 10, 10],
        [1, 1, 4, 0, 5, 1, 1, 1, 5, 0, 11, 0, 10, 10, 10, 10],
        [1, 1, 4, 0, 5, 1, 1, 1, 5, 0, 11, 0, 10, 10, 10, 10],
    ]



    # Map each building to a walkable 0-cell coordinate (row, col).
    building_coords = {
        1: (2, 3),  # e.g. (row, col) near Health Center on a 0 cell
        2: (4, 7),  # Stevenson Hall
        3: (4, 3),  # Library
        4: (12, 3),  # Parking lot D
        5: (11, 6),  # Student Center
        6: (11, 6),  # Recreation Center
        7: (4, 7),  # Darwin Hall
        8: (6, 10),  # Salazar Hall
        9: (11, 11),  # Ives Hall
        10: (8, 12), # Person Theatre
        11: (11, 10), # Information Booth
    }

    print("Available locations:")
    for bid in sorted(location_names.keys()):
        print(f"  {bid}. {location_names[bid]}")

    # Get start building id
    while True:
        try:
            start_id = int(input("Enter the number of your START location: ").strip())
        except ValueError:
            print("Please enter a valid number.")
            continue
        if start_id not in location_names or start_id not in building_coords:
            print("Unknown location id. Please choose one from the list.")
            continue
        break

    # Get goal building id
    while True:
        try:
            goal_id = int(input("Enter the number of your DESTINATION: ").strip())
        except ValueError:
            print("Please enter a valid number.")
            continue
        if goal_id not in location_names or goal_id not in building_coords:
            print("Unknown location id. Please choose one from the list.")
            continue
        if goal_id == start_id:
            print("Destination must be different from start. Choose another.")
            continue
        break

    start = building_coords[start_id]  # (row, col)
    goal  = building_coords[goal_id]   # (row, col)

    # Sanity check: make sure these are within bounds and on 0's
    rows, cols = len(grid), len(grid[0])
    sr, sc = start
    gr, gc = goal

    if not (0 <= sr < rows and 0 <= sc < cols):
        print(f"ERROR: Start coordinate {start} is out of bounds.")
        return
    if not (0 <= gr < rows and 0 <= gc < cols):
        print(f"ERROR: Goal coordinate {goal} is out of bounds.")
        return
    if grid[sr][sc] != 0:
        print(f"ERROR: Start coordinate {start} is not on a walkable (0) cell.")
        return
    if grid[gr][gc] != 0:
        print(f"ERROR: Goal coordinate {goal} is not on a walkable (0) cell.")
        return

    print(f"\nComputing path from {location_names[start_id]} to {location_names[goal_id]}...")

    path, passages, unique_pairs = a_star_with_intersections(grid, start, goal)

    if not path:
        print("No path found between these locations (with current grid and rules).")
        return

    print(f"Path found! Length: {len(path)}")

    print("\n--- Gemma directions ---\n")
    _description = describe_path_with_gemma_ollama(
        path=path,
        passages=passages,
        location_names=location_names,
        building_landmarks=building_landmarks,
        start_building_id=start_id,
        goal_building_id=goal_id,
        model_name="gemma3",  # adjust if your local tag is different
        stream=True,
    )
    _desc = describe_building_with_gemma(
        building_id=goal_id,
        location_names=location_names,
        building_landmarks=building_landmarks,
        model_name="gemma3",
        stream=True,
    )


if __name__ == "__main__":
    location_names = {
        1: "Health Center",
        2: "Stevenson Hall",
        3: "Library",
        4: "Parking lot D",
        5: "Student Center",
        6: "Recreation Center",
        7: "Darwin Hall",
        8: "Salazar Hall",
        9: "Ives Hall",
        10: "Person Theatre",
        11: "Information Booth",
    }

    building_landmarks = {
        1: ["Emergency entrance", "Near the mail room, 80's style architecture"],
        2: ["Modern glass front", "Large open mid area"],
        3: ["Large building seperated into two ground floors", "Large clock tower attached"],
        4: ["Rows of student parking", "Closest lot to Student Center"],
        5: ["Food court inside", "Attached to the Lobo's bar and grill"],
        6: ["Indoor gym", "Visible rock climbing wall inside"],
        7: ["Science building", "Tall and rectangular, near the bacon statue"],
        8: ["Glass Front, offices as well as classrooms, up a staircase from Darwin"],
        9: ["Large Grey building, with lined exterior"],
        10: ["Large theatre building", "Sloped roof and seperated by grass from path"],
        11: ["Small kiosk", "Campus map sign"],
    }

    while True:
        main()






