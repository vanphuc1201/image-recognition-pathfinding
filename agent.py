# Core API
from grid_universe.levels.grid import Level
from grid_universe.state import State
from grid_universe.levels.convert import to_state, from_state
from grid_universe.step import step

# Default renderer used throughout the notebook unless overridden in a cell
from grid_universe.gym_env import Observation, Action
from grid_universe.actions import Action as GridAction
from grid_universe.levels.grid import Level

import heapq
import random
import sys


class Agent:
    """Grid Universe agent template.

    This class is the single public interface that Coursemology will import and
    interact with when evaluating your submission. You should extend the
    internals (add helper classes / functions in other files if you wish) but
    MUST preserve:

    1. The class name: Agent
    2. The public method: step(self, state: Level | Observation) -> Action

    High‑level lifecycle per environment tick:
        state  --->  step(...)  --->  Action

    The "state" object type depends on the task:
    - Task 1 & 2: a fully structured Level instance.
    - Task 3 & 4: a Observation dictionary whose primary observation is an RGBA image
      plus limited structured metadata in the 'info' sub‑dict. In this case you
      typically perform perception to build (or approximate) an internal
      structured representation before planning.

    Performance constraints:
    - Keep per‑step latency small (single CPU, ~1GB RAM). Avoid O(W*H) scans of
      the full grid every step.
    - Determinism helps reproducibility; seed your own RNG if you add any
      stochastic components.

    You may add __init__ parameters (with defaults) if needed for your own
    development, but the grader will instantiate Agent() with no arguments.
    """
    ACTION_TO_INDEX = {
        GridAction.UP: 0,
        GridAction.DOWN: 1,
        GridAction.LEFT: 2,
        GridAction.RIGHT: 3,
        GridAction.USE_KEY: 4,
        GridAction.PICK_UP: 5,
        GridAction.WAIT: 6,
    }

    isCaculate = False
    fullHealthHeuristicTable = None
    twoHealthHeuristicTable = None
    core_positions = []
    path = []
    portal = []
    stepCount = 0
    topScore = -sys.maxsize
    width = 0
    height = 0
    num_cores = 0
    total_num_steps = 0
    level = None
    state = None
    x_exit = 0
    y_exit = 0
    x_key = 0
    y_key = 0
    x_door = 0
    y_door = 0
    x_ghost = 0
    y_ghost = 0
    x_shield = 0
    y_shield = 0
    hasShield = False
    hasGhost = False
    hasKey = False
    isTakeShield = False
    isCanOpenDoor = False
    isOpenDoor = False
    
    def buildHeuristicCore(self, numCore, x, y, withKey):
        self.fullHealthHeuristicTable[withKey][numCore][y][x] = 0

        pq = []
        heapq.heappush(pq, (0, (x, y)))

        while pq:
            current_value, (x, y) = heapq.heappop(pq)
            current_value = -current_value

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy

                if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                    continue

                if 'wall' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    continue
                
                if 'door' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))] and withKey == 0:
                    continue

                new_value = self.fullHealthHeuristicTable[withKey][numCore][y][x] - 3

                if 'coin' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 2
                
                if 'boots' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 5

                if 'shield' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 5

                if 'ghost' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 5

                if self.fullHealthHeuristicTable[withKey][numCore][ny][nx] == -sys.maxsize or new_value > self.fullHealthHeuristicTable[withKey][numCore][ny][nx]:
                    self.fullHealthHeuristicTable[withKey][numCore][ny][nx] = new_value
                    if (nx, ny) in self.portal:
                        for (x, y) in self.portal:
                            self.fullHealthHeuristicTable[withKey][numCore][y][x] = new_value
                            heapq.heappush(pq, (-new_value, (x, y)))
                    else :
                        heapq.heappush(pq, (-new_value, (nx, ny)))

        if self.hasGhost:
            px = 0
            py = 0
            for x in range (-5, 6):
                for y in range (-5, 6):
                    if (abs(x) + abs(y) > 5):
                        continue
                    
                    nx = self.x_ghost+x
                    ny = self.y_ghost+y

                    if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                        continue

                    value = self.fullHealthHeuristicTable[withKey][numCore][ny][nx]

                    if value + (abs(x) + abs(y)) * -3 - 3 > self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost]:
                        self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost] = value + (abs(x) + abs(y)) * -3 - 3
                        px = x
                        py = y
            
            dx = 1 if px > 0 else -1 if px < 0 else 0
            dy = 1 if py > 0 else -1 if py < 0 else 0

            # Start from ghost cell
            base_value = self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost]

            # Fill horizontal path
            if dx != 0:
                for i in range(1, abs(px) + 1):
                    self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost + i * dx] = base_value + 3 * i

            # Fill vertical path
            if dy != 0:
                start_value = self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost + px]
                for j in range(1, abs(py) + 1):
                    self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost + j * dy][self.x_ghost + px] = start_value + 3 * j

            heapq.heappush(pq, (self.fullHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost], (self.x_ghost, self.y_ghost)))
            
            while pq:
                current_value, (x, y) = heapq.heappop(pq)
                current_value = -current_value

                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy

                    if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                        continue

                    if 'wall' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        continue
                    
                    if 'door' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))] and withKey == 0:
                        continue

                    new_value = self.fullHealthHeuristicTable[withKey][numCore][y][x] - 3

                    if 'coin' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 2
                    
                    if 'boots' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 5

                    if 'shield' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 5

                    if 'ghost' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 5

                    if self.fullHealthHeuristicTable[withKey][numCore][ny][nx] == -sys.maxsize or new_value > self.fullHealthHeuristicTable[withKey][numCore][ny][nx]:
                        self.fullHealthHeuristicTable[withKey][numCore][ny][nx] = new_value
                        if (nx, ny) in self.portal:
                            for (x, y) in self.portal:
                                self.fullHealthHeuristicTable[withKey][numCore][y][x] = new_value
                                heapq.heappush(pq, (-new_value, (x, y)))
                        else :
                            heapq.heappush(pq, (-new_value, (nx, ny)))

    def buildtwoHeuristicCore(self, numCore, x, y, withKey):
        self.twoHealthHeuristicTable[withKey][numCore][y][x] = 0

        pq = []
        heapq.heappush(pq, (0, (x, y)))

        while pq:
            current_value, (x, y) = heapq.heappop(pq)
            current_value = -current_value

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = x + dx, y + dy

                if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                    continue

                if 'wall' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    continue
                
                if 'door' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))] and withKey == 0:
                    continue

                if 'spike' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))] and withKey == 0:
                    continue

                new_value = self.twoHealthHeuristicTable[withKey][numCore][y][x] - 3

                if 'coin' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 2
                
                if 'boots' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 5

                if 'shield' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 5

                if 'ghost' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                    new_value += 5

                if self.twoHealthHeuristicTable[withKey][numCore][ny][nx] == -sys.maxsize or new_value > self.twoHealthHeuristicTable[withKey][numCore][ny][nx]:
                    self.twoHealthHeuristicTable[withKey][numCore][ny][nx] = new_value
                    if (nx, ny) in self.portal:
                        for (x, y) in self.portal:
                            self.twoHealthHeuristicTable[withKey][numCore][y][x] = new_value
                            heapq.heappush(pq, (-new_value, (x, y)))
                    else :
                        heapq.heappush(pq, (-new_value, (nx, ny)))

        if self.hasGhost:
            px = 0
            py = 0
            for x in range (-5, 6):
                for y in range (-5, 6):
                    if (abs(x) + abs(y) > 5):
                        continue
                    
                    nx = self.x_ghost+x
                    ny = self.y_ghost+y

                    if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                        continue

                    value = self.twoHealthHeuristicTable[withKey][numCore][ny][nx]

                    if value + (abs(x) + abs(y)) * -3 - 3 > self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost]:
                        self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost] = value + (abs(x) + abs(y)) * -3 - 3
                        px = x
                        py = y
            
            dx = 1 if px > 0 else -1 if px < 0 else 0
            dy = 1 if py > 0 else -1 if py < 0 else 0

            # Start from ghost cell
            base_value = self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost]

            # Fill horizontal path
            if dx != 0:
                for i in range(1, abs(px) + 1):
                    self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost + i * dx] = base_value + 3 * i

            # Fill vertical path
            if dy != 0:
                start_value = self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost + px]
                for j in range(1, abs(py) + 1):
                    self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost + j * dy][self.x_ghost + px] = start_value + 3 * j

            heapq.heappush(pq, (self.twoHealthHeuristicTable[withKey][numCore][self.y_ghost][self.x_ghost], (self.x_ghost, self.y_ghost)))
            
            while pq:
                current_value, (x, y) = heapq.heappop(pq)
                current_value = -current_value

                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy

                    if nx < 0 or nx >= self.width or ny < 0 or ny >= self.height:
                        continue

                    if 'wall' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        continue
                    
                    if 'door' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))] and withKey == 0:
                        continue

                    if 'spike' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))] and withKey == 0:
                        continue

                    new_value = self.twoHealthHeuristicTable[withKey][numCore][y][x] - 3

                    if 'coin' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 2
                    
                    if 'boots' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 5

                    if 'shield' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 5

                    if 'ghost' in [o.appearance.name.value for o in self.level.objects_at((nx, ny))]:
                        new_value += 5

                    if self.twoHealthHeuristicTable[withKey][numCore][ny][nx] == -sys.maxsize or new_value > self.twoHealthHeuristicTable[withKey][numCore][ny][nx]:
                        self.twoHealthHeuristicTable[withKey][numCore][ny][nx] = new_value
                        if (nx, ny) in self.portal:
                            for (x, y) in self.portal:
                                self.twoHealthHeuristicTable[withKey][numCore][y][x] = new_value
                                heapq.heappush(pq, (-new_value, (x, y)))
                        else :
                            heapq.heappush(pq, (-new_value, (nx, ny)))


    def buildHeuristic(self):
        self.fullHealthHeuristicTable = [
                                            [
                                                [
                                                    [-sys.maxsize for _ in range(self.width)]
                                                    for _ in range(self.height)
                                                ]
                                                for _ in range(self.num_cores + 3)
                                            ]
                                            for _ in range(2)
                                        ]
        self.twoHealthHeuristicTable = [
                                            [
                                                [
                                                    [-sys.maxsize for _ in range(self.width)]
                                                    for _ in range(self.height)
                                                ]
                                                for _ in range(self.num_cores + 3)
                                            ]
                                            for _ in range(2)
                                        ]
        
        if self.hasKey:
            self.buildHeuristicCore(self.num_cores+1, self.x_key, self.y_key, 0)
            self.buildHeuristicCore(0, self.x_exit, self.y_exit, 1)
            self.buildtwoHeuristicCore(self.num_cores+1, self.x_key, self.y_key, 0)
            self.buildtwoHeuristicCore(0, self.x_exit, self.y_exit, 1)

        if self.hasShield:
            self.buildHeuristicCore(self.num_cores+2, self.x_shield, self.y_shield, 0)
            self.buildHeuristicCore(self.num_cores+2, self.x_shield, self.y_shield, 1)
            self.buildtwoHeuristicCore(self.num_cores+2, self.x_shield, self.y_shield, 0)
            self.buildtwoHeuristicCore(self.num_cores+2, self.x_shield, self.y_shield, 1)
            
        self.buildHeuristicCore(0, self.x_exit, self.y_exit, 0)
        self.buildtwoHeuristicCore(0, self.x_exit, self.y_exit, 0)

        count = 1
        for core_pos in self.core_positions:
            x_core, y_core = core_pos
            self.buildHeuristicCore(count, x_core, y_core, 0)
            self.buildtwoHeuristicCore(count, x_core, y_core, 0)
            if self.hasKey:
                self.buildHeuristicCore(count, x_core, y_core, 1)
                self.buildtwoHeuristicCore(count, x_core, y_core, 1)
            count += 1

    def stepCore(self, numCore, x, y, agent_id, state, isOpenDoor):
        path_To_Core = []
        topScore = -sys.maxsize
        new_state = None
        isOpenDoor = 1 if isOpenDoor else 0

        visited = [[-sys.maxsize for _ in range(self.level.width)] for _ in range(self.level.height)]
        pq = []
        # (score, tie_breaker, state, path, num_steps)
        heapq.heappush(pq, (0, random.random(), state, [], 0))

        while pq:
            current_score, _, current_state, current_path, num_steps = heapq.heappop(pq)
            if current_state.lose:
                continue
            current_score = -current_score
            current_agent_pos = current_state.position[agent_id]
            x_current = current_agent_pos.x
            y_current = current_agent_pos.y

            if self.total_num_steps + num_steps > 50:
                continue

            #Check if reach core
            if (x_current == x and y_current == y) or current_state.win:
                if current_score > topScore:
                    path_To_Core = current_path
                    topScore = current_score
                    new_state = current_state
                break

            #Check if have gone with better score
            #if visited[y_current][x_current] >= current_score:
            #    continue

            visited[y_current][x_current] = current_score

            for action in list(GridAction):
            
                if action == GridAction.PICK_UP:
                    can_pickup = False
                    for obj in from_state(current_state).objects_at((x_current, y_current)):
                        if obj.appearance.name.value in ["coin", "shield", "key", "boots", "ghost", "core"]:
                            can_pickup = True
                            break
                    if not can_pickup:
                        continue
                
                if action == GridAction.USE_KEY:
                    door_nearby = False
                    # Check all adjacent cells for a locked door
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x_current + dx, y_current + dy
                        if 0 <= nx < self.width and 0 <= ny < self.height:
                            for obj in from_state(current_state).objects_at((nx, ny)):
                                if obj.appearance.name.value == "door" and obj.locked is not None:
                                    door_nearby = True
                                    break
                    
                    if not (self.isCanOpenDoor and door_nearby):
                        continue
                
                next_state = step(current_state, action)
                next_agent_pos = next_state.position[agent_id]
                x_next = next_agent_pos.x
                y_next = next_agent_pos.y

                if next_state.lose:
                    continue

                # Boundary check to prevent index errors
                if not (0 <= x_next < self.level.width and 0 <= y_next < self.level.height):
                    continue
                
                health_id = next(iter(next_state.health.keys()))
                health = next_state.health[agent_id].health

                agentHasShield = False
                for effect_id in next_state.status[agent_id].effect_ids:
                    appearance = next_state.appearance[effect_id]
                    if appearance.name.name == "SHIELD":
                        agentHasShield = True

                #Check which value is true
                if health > 2 or agentHasShield:
                    heuristic_value = self.fullHealthHeuristicTable[isOpenDoor][numCore][y_next][x_next]
                else:
                    heuristic_value = self.twoHealthHeuristicTable[isOpenDoor][numCore][y_next][x_next]
                    if self.hasShield and not self.isTakeShield and numCore != self.num_cores+2:
                        if self.fullHealthHeuristicTable[isOpenDoor][self.num_cores+2][y_next][x_next] + self.fullHealthHeuristicTable[isOpenDoor][numCore][y_next][x_next] > heuristic_value:
                            self.state = self.stepCore(self.num_cores+2, self.x_shield, self.y_shield, agent_id, self.state, isOpenDoor)
                            self.isTakeShield = True
                            return self.stepCore(numCore, x, y, agent_id, self.state, isOpenDoor) 

                # If meet wall or door without key, skip
                if heuristic_value == -sys.maxsize:
                    continue
                
                #if self.hasKey:
                #    print(heuristic_value, x_next, y_next, isOpenDoor)

                #valueIfOpen = 1
                #for o in from_state(next_state).objects_at((self.x_door, self.y_door)):
                #    if o.appearance.name.value == "door":
                #        if o.locked is not None:
                #            valueIfOpen = 0

                new_score = next_state.score + heuristic_value
                new_path = current_path + [action]

                #print (action, next_state.score)

                heapq.heappush(pq, (-new_score, random.random(), next_state, new_path, num_steps + 1))
        
        self.total_num_steps += len(path_To_Core)
        self.path.extend(path_To_Core)
        if numCore != 0:
            self.path.append(GridAction.PICK_UP)
            new_state = step(new_state, GridAction.PICK_UP)
        return new_state

    #Give the next action based on the heuristic table
    def stepenvironment(self, level) -> GridAction:
        if not self.isCaculate:
            self.level = level
            self.state = to_state(level)
            self. width = level.width
            self.height = level.height
            self.core_positions = []
            self.portal = []
            for y in range(level.height):
                for x in range(level.width):
                    objs = level.objects_at((x, y))
                    for o in objs:
                        if o.appearance.name.value == "portal":
                            self.portal.append((x, y))
                        if o.appearance.name.value == "core":
                            self.core_positions.append((x, y))
                        if o.appearance.name.value == "key":
                            self.x_key = x
                            self.y_key = y
                            self.hasKey = True
                        if o.appearance.name.value == "ghost":
                            self.x_ghost = x
                            self.y_ghost = y
                            self.hasGhost = True
                        if o.appearance.name.value == "shield":
                            self.x_shield = x
                            self.y_shield = y
                            self.hasShield = True
                        if o.appearance.name.value == "door":
                            self.x_door = x
                            self.y_door = y
            self.num_cores = len(self.core_positions)
            exit_id, exit_obj = next(iter(self.state.exit.items()))
            exit_pos = self.state.position[exit_id]
            self.x_exit, self.y_exit = exit_pos.x, exit_pos.y
            self.buildHeuristic()
            self.isCaculate = True
        else:
            if len(self.path) > 0:
                return self.path.pop(0)
            else:
                return random.choice(list(GridAction))

        #print("Heuristic Table:")
        #for row in self.fullHealthHeuristicTable[0][self.num_cores+2]:
        #    print(row)

        agent_id = next(iter(self.state.agent.keys()))

        visited_core = [False for _ in range(self.num_cores)]
        for i in range(self.num_cores):
            current_agent_pos = self.state.position[agent_id]
            x_current = current_agent_pos.x
            y_current = current_agent_pos.y

            if not self.isCanOpenDoor:
                #Check if take key is better
                heuWithoutKey = 0
                heuWithKey = self.fullHealthHeuristicTable[0][self.num_cores+1][y_current][x_current]
                for j in range(self.num_cores):
                    if visited_core[j]:
                        continue
                    heuWithKey += self.fullHealthHeuristicTable[1][j][self.y_key][self.x_key]
                    heuWithoutKey += self.fullHealthHeuristicTable[0][j][y_current][x_current]

                if heuWithKey > heuWithoutKey:
                    #Take key
                    self.state = self.stepCore(self.num_cores+1, self.x_key, self.y_key, agent_id, self.state, 0)
                    self.isCanOpenDoor = True

            coreToGo = (0, 0)
            num_Core_To_Go = -1
            maxHeu = -sys.maxsize

            for j in range(self.num_cores):
                if visited_core[j]:
                    continue

                if (maxHeu == -sys.maxsize or self.fullHealthHeuristicTable[0][j+1][y_current][x_current] >= maxHeu):
                    maxHeu = self.fullHealthHeuristicTable[0][j+1][y_current][x_current]
                    coreToGo = self.core_positions[j]
                    num_Core_To_Go = j + 1

            visited_core[num_Core_To_Go - 1] = True
            self.state = self.stepCore(num_Core_To_Go, coreToGo[0], coreToGo[1], agent_id, self.state, self.isCanOpenDoor)

        current_agent_pos = self.state.position[agent_id]
        x_current = current_agent_pos.x
        y_current = current_agent_pos.y
        
        if not self.isCanOpenDoor and self.hasKey:
            if self.fullHealthHeuristicTable[0][self.num_cores+1][y_current][x_current] + self.fullHealthHeuristicTable[1][0][self.y_key][self.x_key] > self.fullHealthHeuristicTable[0][0][y_current][x_current]:
                #Take key
                self.state = self.stepCore(self.num_cores+1, self.x_key, self.y_key, agent_id, self.state, 0)
                self.isCanOpenDoor = True

        last_State = self.stepCore(0, self.x_exit, self.y_exit, agent_id, self.state, self.isCanOpenDoor)

        #print("Chosen Path:", self.path)
        return self.path.pop(0)

        

    def __init__(self):
        """Initialize your agent.

        Put all one‑time setup here (e.g., loading a decoded cipher mapping,
        hardcoded ML model weights, precomputing heuristic tables). Keep it fast
        and memory‑light to respect platform limits.
        """
        pass
        

    def step(self, state: Level | Observation) -> Action:
        """Return the next action given the current environment state.

        Parameters
        ----------
        state : Level | Observation
            - If a Level instance (Tasks 1 & 2): you have direct, structured
              access to grid, entities, objective message, score, etc.
            - If a Observation dict (Task 3 and Capstone): contains 'image' (H×W×4 RGBA uint8)
              plus 'info' sub‑dictionary (agent stats, partial config, message).
              You likely need to parse the image into an internal representation.

        Returns
        -------
        Action
            A valid action from the Action enum. Must always return a member;
            never return None. If your planner cannot produce an action in time,
            prefer a safe fallback (often Action.WAIT) while you recover.
        """
        if (state.__class__ == Level):
            return self.ACTION_TO_INDEX[self.stepenvironment(state)]
        else:
            return random.choice(list(Action))