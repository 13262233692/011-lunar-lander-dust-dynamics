const { v4: uuidv4 } = require('uuid');

class TaskGraphPlanner {
    constructor(worldSize = 100, gridResolution = 50) {
        this.worldSize = worldSize;
        this.gridResolution = gridResolution;
        this.cellSize = worldSize / gridResolution;
        this.halfSize = worldSize / 2;

        this.taskGraph = {
            nodes: new Map(),
            edges: new Map(),
            activeTasks: new Map(),
            completedTasks: [],
            failedTasks: []
        };

        this.costGrid = new Float32Array(gridResolution * gridResolution);
        this.riskGrid = new Float32Array(gridResolution * gridResolution);
        this._initializeGrids();

        this.planningHistory = [];
        this.replanningEvents = [];
        this.dStarLite = new Map();
    }

    _initializeGrids() {
        for (let i = 0; i < this.gridResolution * this.gridResolution; i++) {
            const { x, z } = this._indexToWorld(i);
            const baseCost = 1.0;
            const edgeDist = Math.max(
                Math.abs(x) - (this.halfSize - 5),
                Math.abs(z) - (this.halfSize - 5),
                0
            );
            this.costGrid[i] = baseCost + edgeDist * 0.15;
            this.riskGrid[i] = 0.0;
        }
    }

    _worldToIndex(x, z) {
        const ix = Math.floor((x + this.halfSize) / this.cellSize);
        const iz = Math.floor((z + this.halfSize) / this.cellSize);
        return Math.max(0, Math.min(this.gridResolution - 1, ix)) +
               Math.max(0, Math.min(this.gridResolution - 1, iz)) * this.gridResolution;
    }

    _indexToWorld(index) {
        const ix = index % this.gridResolution;
        const iz = Math.floor(index / this.gridResolution);
        return {
            x: -this.halfSize + (ix + 0.5) * this.cellSize,
            z: -this.halfSize + (iz + 0.5) * this.cellSize
        };
    }

    _heuristic(aIndex, bIndex) {
        const a = this._indexToWorld(aIndex);
        const b = this._indexToWorld(bIndex);
        const dx = a.x - b.x;
        const dz = a.z - b.z;
        return Math.sqrt(dx * dx + dz * dz);
    }

    _getNeighbors(index) {
        const neighbors = [];
        const ix = index % this.gridResolution;
        const iz = Math.floor(index / this.gridResolution);
        for (let dx = -1; dx <= 1; dx++) {
            for (let dz = -1; dz <= 1; dz++) {
                if (dx === 0 && dz === 0) continue;
                const nx = ix + dx;
                const nz = iz + dz;
                if (nx >= 0 && nx < this.gridResolution && nz >= 0 && nz < this.gridResolution) {
                    const nIdx = nx + nz * this.gridResolution;
                    const stepCost = (dx !== 0 && dz !== 0) ? 1.414 : 1.0;
                    neighbors.push({ index: nIdx, cost: stepCost * (this.costGrid[nIdx] + this.riskGrid[nIdx] * 5) });
                }
            }
        }
        return neighbors;
    }

    planAStar(startX, startZ, goalX, goalZ, constraints = {}) {
        const startTime = Date.now();
        const startIdx = this._worldToIndex(startX, startZ);
        const goalIdx = this._worldToIndex(goalX, goalZ);

        const maxIterations = constraints.maxIterations || this.gridResolution * this.gridResolution * 4;

        const openSet = new Map();
        const closedSet = new Set();
        const cameFrom = new Map();
        const gScore = new Map();
        const fScore = new Map();

        openSet.set(startIdx, this._heuristic(startIdx, goalIdx));
        gScore.set(startIdx, 0);
        fScore.set(startIdx, this._heuristic(startIdx, goalIdx));

        let iterations = 0;
        let success = false;
        let currentIdx = startIdx;

        while (openSet.size > 0 && iterations < maxIterations) {
            iterations++;

            let lowestF = Infinity;
            currentIdx = -1;
            for (const [idx, f] of openSet) {
                if (f < lowestF) {
                    lowestF = f;
                    currentIdx = idx;
                }
            }

            if (currentIdx === goalIdx || currentIdx === -1) {
                success = currentIdx === goalIdx;
                break;
            }

            openSet.delete(currentIdx);
            closedSet.add(currentIdx);

            for (const neighbor of this._getNeighbors(currentIdx)) {
                if (closedSet.has(neighbor.index)) continue;

                const tentativeG = (gScore.get(currentIdx) || 0) + neighbor.cost;
                const prevG = gScore.has(neighbor.index) ? gScore.get(neighbor.index) : Infinity;

                if (tentativeG < prevG) {
                    cameFrom.set(neighbor.index, currentIdx);
                    gScore.set(neighbor.index, tentativeG);
                    const h = this._heuristic(neighbor.index, goalIdx);
                    fScore.set(neighbor.index, tentativeG + h);
                    if (!openSet.has(neighbor.index)) {
                        openSet.set(neighbor.index, tentativeG + h);
                    }
                }
            }
        }

        const path = [];
        if (success || cameFrom.size > 0) {
            let ci = success ? goalIdx : currentIdx;
            while (cameFrom.has(ci)) {
                const w = this._indexToWorld(ci);
                path.unshift({ x: w.x, z: w.z, index: ci });
                ci = cameFrom.get(ci);
            }
            const sw = this._indexToWorld(startIdx);
            path.unshift({ x: sw.x, z: sw.z, index: startIdx });
        }

        const planDuration = Date.now() - startTime;
        const planRecord = {
            id: uuidv4(),
            algorithm: 'A*',
            start: { x: startX, z: startZ },
            goal: { x: goalX, z: goalZ },
            path,
            pathLength: path.length,
            pathCost: gScore.get(goalIdx) || 0,
            iterations,
            success,
            duration: planDuration,
            timestamp: Date.now()
        };

        this.planningHistory.push(planRecord);
        if (this.planningHistory.length > 100) this.planningHistory.shift();

        return planRecord;
    }

    updateRiskFromSim(simRiskGrid, simResolution = 64, simWorldSize = 100) {
        const scale = this.gridResolution / simResolution;
        for (let ix = 0; ix < this.gridResolution; ix++) {
            for (let iz = 0; iz < this.gridResolution; iz++) {
                const six = Math.floor(ix / scale);
                const siz = Math.floor(iz / scale);
                const simIdx = six + siz * simResolution;
                const myIdx = ix + iz * this.gridResolution;
                if (simIdx >= 0 && simIdx < simRiskGrid.length) {
                    this.riskGrid[myIdx] = Math.min(1.0, this.riskGrid[myIdx] * 0.8 + simRiskGrid[simIdx] * 0.2);
                }
            }
        }
    }

    addObstacle(x, z, radius, severity = 1.0) {
        const startIdx = this._worldToIndex(x - radius, z - radius);
        const endIdx = this._worldToIndex(x + radius, z + radius);
        const startIx = startIdx % this.gridResolution;
        const startIz = Math.floor(startIdx / this.gridResolution);
        const endIx = endIdx % this.gridResolution;
        const endIz = Math.floor(endIdx / this.gridResolution);

        for (let ix = startIx; ix <= Math.min(endIx, this.gridResolution - 1); ix++) {
            for (let iz = startIz; iz <= Math.min(endIz, this.gridResolution - 1); iz++) {
                const w = this._indexToWorld(ix + iz * this.gridResolution);
                const dx = w.x - x;
                const dz = w.z - z;
                const dist = Math.sqrt(dx * dx + dz * dz);
                if (dist < radius) {
                    const falloff = Math.exp(-Math.pow(dist / Math.max(radius * 0.5, 0.5), 2));
                    const myIdx = ix + iz * this.gridResolution;
                    this.riskGrid[myIdx] = Math.min(1.0, this.riskGrid[myIdx] + severity * falloff);
                    this.costGrid[myIdx] = Math.min(10.0, this.costGrid[myIdx] + severity * falloff * 3);
                }
            }
        }

        this.replanningEvents.push({
            type: 'OBSTACLE_ADDED',
            x, z, radius, severity,
            timestamp: Date.now()
        });
    }

    replanIfNecessary(taskId, currentX, currentZ, path, thresholdRisk = 0.5) {
        if (!path || path.length < 3) return { replanned: false, reason: 'path_too_short' };

        let needReplan = false;
        let trigger = '';

        for (let i = 0; i < Math.min(path.length, 10); i++) {
            const p = path[i];
            const idx = this._worldToIndex(p.x, p.z);
            if (this.riskGrid[idx] > thresholdRisk) {
                needReplan = true;
                trigger = `high_risk_at_waypoint_${i}(risk=${this.riskGrid[idx].toFixed(2)})`;
                break;
            }
        }

        if (!needReplan) {
            const nextWp = path[Math.min(2, path.length - 1)];
            const dx = nextWp.x - currentX;
            const dz = nextWp.z - currentZ;
            const deviation = Math.sqrt(dx * dx + dz * dz);
            if (deviation > 6.0) {
                needReplan = true;
                trigger = `off_path_deviation=${deviation.toFixed(1)}m`;
            }
        }

        if (!needReplan) {
            return { replanned: false, reason: 'no_issue' };
        }

        const task = this.taskGraph.activeTasks.get(taskId);
        if (!task) return { replanned: false, reason: 'task_not_found' };

        const newPlan = this.planAStar(currentX, currentZ, task.goal.x, task.goal.z);

        if (newPlan.success && task) {
            task.currentPath = newPlan.path;
            task.replanCount = (task.replanCount || 0) + 1;
            task.lastReplannedAt = Date.now();

            this.replanningEvents.push({
                type: 'TASK_REPLANNED',
                taskId,
                trigger,
                oldPathLength: path.length,
                newPathLength: newPlan.path.length,
                timestamp: Date.now()
            });
        }

        return {
            replanned: newPlan.success,
            trigger,
            newPlan,
            reason: newPlan.success ? 'replan_ok' : 'replan_failed'
        };
    }

    createTask(type, start, goal, params = {}) {
        const taskId = `task_${uuidv4().substring(0, 12)}`;
        const plan = this.planAStar(start.x, start.z, goal.x, goal.z);

        const task = {
            id: taskId,
            type,
            name: params.name || `${type}_${taskId.substring(5, 10)}`,
            priority: params.priority || 50,
            landerId: params.landerId || null,
            start,
            goal,
            currentPath: plan.path,
            currentWaypointIndex: 0,
            status: 'CREATED',
            progress: 0.0,
            plan,
            replanCount: 0,
            createdAt: Date.now(),
            startedAt: null,
            completedAt: null,
            params,
            constraints: params.constraints || {},
            metadata: params.metadata || {}
        };

        this.taskGraph.activeTasks.set(taskId, task);

        this._addTaskNode(task);

        return task;
    }

    _addTaskNode(task) {
        const nodeId = `node_${task.id}`;
        this.taskGraph.nodes.set(nodeId, {
            id: nodeId,
            taskId: task.id,
            type: 'TASK',
            status: task.status,
            createdAt: Date.now()
        });
    }

    updateTaskProgress(taskId, currentX, currentZ) {
        const task = this.taskGraph.activeTasks.get(taskId);
        if (!task || !task.currentPath) return null;

        let nearestIdx = 0;
        let nearestDist = Infinity;
        for (let i = task.currentWaypointIndex; i < task.currentPath.length; i++) {
            const p = task.currentPath[i];
            const dx = p.x - currentX;
            const dz = p.z - currentZ;
            const d = Math.sqrt(dx * dx + dz * dz);
            if (d < nearestDist) {
                nearestDist = d;
                nearestIdx = i;
            }
        }

        task.currentWaypointIndex = Math.max(task.currentWaypointIndex, nearestIdx);
        task.progress = Math.min(0.99, task.currentWaypointIndex / Math.max(1, task.currentPath.length - 1));

        const totalPath = task.currentPath.length - 1;
        const curr = Math.min(task.currentWaypointIndex + 2, task.currentPath.length - 1);
        if (curr >= totalPath) {
            task.progress = 1.0;
        }

        return {
            taskId,
            waypoint: task.currentWaypointIndex,
            progress: task.progress,
            nextWaypoint: task.currentPath[Math.min(task.currentWaypointIndex + 1, task.currentPath.length - 1)],
            nearestDistance: nearestDist
        };
    }

    completeTask(taskId, success = true, result = {}) {
        const task = this.taskGraph.activeTasks.get(taskId);
        if (!task) return null;

        task.status = success ? 'COMPLETED' : 'FAILED';
        task.completedAt = Date.now();
        task.result = result;

        this.taskGraph.activeTasks.delete(taskId);
        if (success) {
            this.taskGraph.completedTasks.push(task);
            if (this.taskGraph.completedTasks.length > 200) this.taskGraph.completedTasks.shift();
        } else {
            this.taskGraph.failedTasks.push(task);
            if (this.taskGraph.failedTasks.length > 200) this.taskGraph.failedTasks.shift();
        }

        return task;
    }

    getActiveTasks() {
        return Array.from(this.taskGraph.activeTasks.values()).sort((a, b) => a.priority - b.priority);
    }

    getTaskGraphSummary() {
        const activeTasks = this.getActiveTasks();
        return {
            nodes: {
                total: this.taskGraph.nodes.size,
                active: activeTasks.length,
                completed: this.taskGraph.completedTasks.length,
                failed: this.taskGraph.failedTasks.length
            },
            planning: {
                total_plans: this.planningHistory.length,
                recent_plans: this.planningHistory.slice(-10).map(p => ({
                    id: p.id,
                    success: p.success,
                    length: p.pathLength,
                    duration: p.duration
                })),
                replan_events: this.replanningEvents.slice(-20)
            },
            grid_stats: {
                avg_cost: this.costGrid.reduce((s, v) => s + v, 0) / this.costGrid.length,
                avg_risk: this.riskGrid.reduce((s, v) => s + v, 0) / this.riskGrid.length,
                max_risk: Math.max(...this.riskGrid)
            },
            active_tasks: activeTasks.map(t => ({
                id: t.id,
                name: t.name,
                type: t.type,
                status: t.status,
                progress: t.progress,
                replanning: (t.replanCount || 0) > 0,
                path_version: t.replanCount || 0,
                start: t.start,
                goal: t.goal,
                path: (t.currentPath || []).map(p => ({ x: p.x, z: p.z }))
            })),
            replanning_count: this.replanningEvents.length,
            completed_tasks: this.taskGraph.completedTasks.length
        };
    }

    getPlanningGrid() {
        return {
            resolution: this.gridResolution,
            worldSize: this.worldSize,
            costs: Array.from(this.costGrid),
            risks: Array.from(this.riskGrid)
        };
    }
}

module.exports = TaskGraphPlanner;
