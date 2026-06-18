const express = require('express');
const http = require('http');
const { Server: SocketIOServer } = require('socket.io');
const cors = require('cors');
const path = require('path');

const SimulationBridge = require('./simulationBridge');
const MissionScheduler = require('./missionScheduler');
const TaskGraphPlanner = require('./taskGraphPlanner');

const PORT = process.env.BACKEND_PORT || 3000;
const FRONTEND_PORT = process.env.FRONTEND_PORT || 5173;

const app = express();
app.use(cors({
    origin: [`http://localhost:${FRONTEND_PORT}`, `http://127.0.0.1:${FRONTEND_PORT}`, /^http:\/\/192\.168\.\d+\.\d+/],
    credentials: true
}));
app.use(express.json());

const server = http.createServer(app);
const io = new SocketIOServer(server, {
    cors: {
        origin: "*",
        methods: ["GET", "POST", "PUT", "DELETE"]
    },
    pingInterval: 10000,
    pingTimeout: 5000,
    maxHttpBufferSize: 50e6
});

const simBridge = new SimulationBridge();
const scheduler = new MissionScheduler(simBridge);
const taskPlanner = new TaskGraphPlanner(100, 40);

app.get('/api/health', (req, res) => {
    res.json({
        status: 'ok',
        timestamp: Date.now(),
        sim: simBridge.getStatus(),
        stats: scheduler.getStats()
    });
});

app.get('/api/sites', (req, res) => {
    res.json({ sites: scheduler.getAllSites() });
});

app.post('/api/sites', (req, res) => {
    try {
        const site = scheduler.addSite(req.body);
        res.status(201).json({ site });
    } catch (e) {
        res.status(400).json({ error: e.message });
    }
});

app.delete('/api/sites/:siteId', (req, res) => {
    try {
        const ok = scheduler.removeSite(req.params.siteId);
        res.json({ success: ok });
    } catch (e) {
        res.status(400).json({ error: e.message });
    }
});

app.get('/api/missions', (req, res) => {
    res.json({
        missions: scheduler.getAllMissions(),
        active: scheduler.getActiveMission(),
        queue: scheduler.getQueue()
    });
});

app.get('/api/missions/:missionId', (req, res) => {
    const mission = scheduler.getMission(req.params.missionId);
    if (!mission) {
        res.status(404).json({ error: 'Mission not found' });
    } else {
        res.json({ mission });
    }
});

app.post('/api/missions', (req, res) => {
    try {
        const { siteId, ...options } = req.body;
        if (!siteId) {
            return res.status(400).json({ error: 'siteId required' });
        }
        const mission = scheduler.createMission(siteId, options);
        io.emit('mission:created', mission);
        res.status(201).json({ mission });
    } catch (e) {
        res.status(400).json({ error: e.message });
    }
});

app.post('/api/missions/control/:action', (req, res) => {
    const action = req.params.action;
    let result;
    switch (action) {
        case 'pause':
            result = scheduler.pauseActiveMission();
            break;
        case 'resume':
            result = scheduler.resumeActiveMission();
            break;
        case 'reset':
            scheduler.resetAll();
            result = true;
            break;
        default:
            return res.status(400).json({ error: 'Unknown action' });
    }
    res.json({ success: result });
});

app.post('/api/simulation/speed', (req, res) => {
    const speed = parseFloat(req.body.value);
    if (isNaN(speed) || speed < 0.1 || speed > 10) {
        return res.status(400).json({ error: 'Invalid speed (0.1 - 10)' });
    }
    scheduler.setSimulationSpeed(speed);
    res.json({ success: true, speed });
});

app.get('/api/stats', (req, res) => {
    res.json({
        ...scheduler.getStats(),
        sim: simBridge.getStatus()
    });
});

app.get('/api/taskgraph', (req, res) => {
    res.json({
        summary: taskPlanner.getTaskGraphSummary(),
        activeTasks: taskPlanner.getActiveTasks()
    });
});

app.get('/api/taskgraph/grid', (req, res) => {
    res.json(taskPlanner.getPlanningGrid());
});

app.post('/api/taskgraph/plan', (req, res) => {
    try {
        const { start, goal, type = 'LANDING', params = {} } = req.body || {};
        if (!start || !goal) {
            return res.status(400).json({ error: 'start and goal required' });
        }
        const task = taskPlanner.createTask(type, start, goal, params);
        io.emit('taskgraph:task_created', { task });
        res.status(201).json({ task });
    } catch (e) {
        res.status(400).json({ error: e.message });
    }
});

app.post('/api/taskgraph/replan/:taskId', (req, res) => {
    try {
        const { currentX, currentZ } = req.body || {};
        const task = taskPlanner.taskGraph.activeTasks.get(req.params.taskId);
        if (!task) return res.status(404).json({ error: 'Task not found' });
        const result = taskPlanner.replanIfNecessary(
            req.params.taskId,
            currentX ?? task.start.x,
            currentZ ?? task.start.z,
            task.currentPath
        );
        io.emit('taskgraph:replan', { taskId: req.params.taskId, result });
        res.json({ result });
    } catch (e) {
        res.status(400).json({ error: e.message });
    }
});

app.post('/api/taskgraph/obstacle', (req, res) => {
    try {
        const { x, z, radius, severity = 1.0 } = req.body || {};
        taskPlanner.addObstacle(x, z, radius, severity);
        io.emit('taskgraph:obstacle_added', { x, z, radius, severity });
        res.json({ success: true });
    } catch (e) {
        res.status(400).json({ error: e.message });
    }
});

io.on('connection', (socket) => {
    const clientId = socket.id.substring(0, 8);
    console.log(`[中台] 前端连接: ${clientId}`);
    
    socket.emit('system:init', {
        status: simBridge.getStatus(),
        sites: scheduler.getAllSites(),
        missions: scheduler.getAllMissions(),
        activeMission: scheduler.getActiveMission(),
        stats: scheduler.getStats(),
        timestamp: Date.now()
    });

    if (simBridge.terrainData) {
        socket.emit('terrain:data', {
            data: simBridge.terrainData,
            timestamp: Date.now()
        });
    }

    socket.on('mission:create', (payload) => {
        try {
            const { siteId, ...options } = payload || {};
            if (!siteId) {
                socket.emit('error:message', { message: '缺少着陆点ID' });
                return;
            }
            const mission = scheduler.createMission(siteId, options);
        } catch (e) {
            socket.emit('error:message', { message: e.message });
        }
    });

    socket.on('mission:start', (payload) => {
        const { siteId } = payload || {};
        if (!siteId) return;
        
        try {
            scheduler.createMission(siteId);
        } catch (e) {
            socket.emit('error:message', { message: e.message });
        }
    });

    socket.on('mission:pause', () => {
        scheduler.pauseActiveMission();
    });

    socket.on('mission:resume', () => {
        scheduler.resumeActiveMission();
    });

    socket.on('mission:reset', () => {
        scheduler.resetAll();
    });

    socket.on('simulation:speed', (payload) => {
        const value = parseFloat(payload?.value);
        if (!isNaN(value)) {
            scheduler.setSimulationSpeed(value);
        }
    });

    socket.on('site:add', (payload) => {
        try {
            scheduler.addSite(payload || {});
        } catch (e) {
            socket.emit('error:message', { message: e.message });
        }
    });

    socket.on('site:remove', (payload) => {
        try {
            scheduler.removeSite(payload?.siteId);
        } catch (e) {
            socket.emit('error:message', { message: e.message });
        }
    });

    socket.on('terrain:request', () => {
        if (simBridge.terrainData) {
            socket.emit('terrain:data', {
                data: simBridge.terrainData,
                timestamp: Date.now()
            });
        } else {
            simBridge.requestTerrain();
        }
    });

    socket.on('state:request', () => {
        simBridge.requestState();
    });

    socket.on('system:ping', () => {
        socket.emit('system:pong', {
            timestamp: Date.now(),
            connected: simBridge.connected
        });
    });

    socket.on('disconnect', (reason) => {
        console.log(`[中台] 前端断开: ${clientId} (${reason})`);
    });
});

simBridge.on('connected', () => {
    io.emit('sim:connected', { timestamp: Date.now() });
    scheduler.getAllSites().forEach(s => simBridge.addLandingSite(s));
});

simBridge.on('disconnected', () => {
    io.emit('sim:disconnected', { timestamp: Date.now() });
});

simBridge.on('terrain', (data) => {
    io.emit('terrain:data', {
        data,
        timestamp: Date.now()
    });
});

simBridge.on('state', ({ data, latencyMs, timestamp, missionId }) => {
    if (missionId) {
        scheduler.addTelemetry(missionId, data, latencyMs);
    }

    if (data?.ai?.risk_map?.grid) {
        const rl = data.ai.risk_map.grid.length;
        const side = Math.floor(Math.sqrt(rl));
        if (side * side === rl) {
            try {
                taskPlanner.updateRiskFromSim(data.ai.risk_map.grid, side, data.ai.risk_map.world_size || 100);
            } catch (_) {}
        }
        data.ai.risk_map.craters?.forEach(c => {
            if (c.x !== undefined && c.z !== undefined && c.radius) {
                taskPlanner.addObstacle(c.x, c.z, c.radius * 0.8, (c.severity || 0.5) * 0.6);
            }
        });
    }

    if (data?.lander?.position) {
        const activeTasks = taskPlanner.getActiveTasks();
        activeTasks.forEach(task => {
            if (!missionId || task.landerId === missionId) {
                const update = taskPlanner.updateTaskProgress(
                    task.id, data.lander.position[0], data.lander.position[2]
                );
                if (update && Math.random() < 0.05) {
                    const replan = taskPlanner.replanIfNecessary(
                        task.id, data.lander.position[0], data.lander.position[2], task.currentPath
                    );
                    if (replan.replanned) {
                        io.emit('taskgraph:replan', { taskId: task.id, result: replan });
                    }
                }
                if (update?.progress >= 0.98 && data.lander.landed) {
                    taskPlanner.completeTask(task.id, true, { lander_position: data.lander.position });
                }
            }
        });
    }
    
    io.emit('sim:state', {
        data,
        latencyMs,
        timestamp,
        missionId,
        activeMission: scheduler.getActiveMission(),
        taskgraph: taskPlanner.getTaskGraphSummary()
    });
});

simBridge.on('mission_started', (data) => {
    const mission = scheduler.missions.get(data.mission_id);
    if (mission) {
        mission.status = 'running';
        mission.startedAt = mission.startedAt || new Date().toISOString();
    }
    io.emit('mission:started', {
        data,
        mission,
        timestamp: Date.now()
    });
});

simBridge.on('mission_completed', (data) => {
    scheduler.onMissionCompleted(data);
    io.emit('mission:completed', {
        data,
        mission: scheduler.missions.get(data.mission_id),
        stats: scheduler.getStats(),
        timestamp: Date.now()
    });
});

simBridge.on('mission_reset', () => {
    io.emit('mission:reset', { timestamp: Date.now() });
});

simBridge.on('landing_site_added', (data) => {
    io.emit('site:added', {
        data,
        sites: scheduler.getAllSites(),
        timestamp: Date.now()
    });
});

scheduler.on('mission_created', (mission) => {
    io.emit('mission:created', {
        mission,
        missions: scheduler.getAllMissions(),
        timestamp: Date.now()
    });
});

scheduler.on('mission_paused', (mission) => {
    io.emit('mission:paused', {
        mission,
        timestamp: Date.now()
    });
});

scheduler.on('mission_resumed', (mission) => {
    io.emit('mission:resumed', {
        mission,
        timestamp: Date.now()
    });
});

scheduler.on('all_reset', () => {
    io.emit('missions:reset', {
        missions: scheduler.getAllMissions(),
        timestamp: Date.now()
    });
});

setInterval(() => {
    simBridge.ping();
}, 5000);

simBridge.on('pong', (msg) => {
    io.emit('system:latency', {
        simLatencyMs: msg.roundTripMs,
        fps: msg.fps,
        clientCount: msg.client_count,
        timestamp: Date.now()
    });
});

server.listen(PORT, '0.0.0.0', () => {
    console.log('==============================================');
    console.log('  月球着陆模拟系统 - 中台服务启动');
    console.log('==============================================');
    console.log(`  HTTP/API  : http://localhost:${PORT}`);
    console.log(`  Socket.IO : ws://localhost:${PORT}`);
    console.log(`  仿真桥接 : ws://${simBridge.host}:${simBridge.port}`);
    console.log(`  前端地址  : http://localhost:${FRONTEND_PORT}`);
    console.log('----------------------------------------------');
    console.log(`  初始化着陆点: ${scheduler.getAllSites().length} 个`);
    console.log('  等待仿真层连接...');
    console.log('==============================================');
});

process.on('SIGINT', () => {
    console.log('\n[中台] 正在关闭...');
    server.close(() => process.exit(0));
});

process.on('uncaughtException', (err) => {
    console.error('[中台] 未捕获异常:', err.message);
    console.error(err.stack);
});
