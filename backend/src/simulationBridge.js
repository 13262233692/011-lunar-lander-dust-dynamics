const WebSocket = require('ws');
const EventEmitter = require('events');

class SimulationBridge extends EventEmitter {
    constructor(config = {}) {
        super();
        this.host = config.simHost || process.env.SIM_HOST || 'localhost';
        this.port = config.simPort || process.env.SIM_PORT || 8765;
        this.ws = null;
        this.connected = false;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 50;
        this.reconnectDelay = 1000;
        this.terrainData = null;
        this.latestState = null;
        this._connect();
    }

    _connect() {
        const url = `ws://${this.host}:${this.port}`;
        console.log(`[中台-仿真桥] 连接仿真层: ${url}`);
        
        try {
            this.ws = new WebSocket(url);
        } catch (e) {
            console.error(`[中台-仿真桥] 创建连接失败: ${e.message}`);
            this._scheduleReconnect();
            return;
        }

        this.ws.on('open', () => {
            this.connected = true;
            this.reconnectAttempts = 0;
            console.log('[中台-仿真桥] 仿真层连接成功');
            this.emit('connected');
        });

        this.ws.on('message', (data) => {
            try {
                const msg = JSON.parse(data.toString());
                this._handleMessage(msg);
            } catch (e) {
                console.error(`[中台-仿真桥] 消息解析失败: ${e.message}`);
            }
        });

        this.ws.on('error', (err) => {
            console.error(`[中台-仿真桥] WebSocket错误: ${err.message}`);
        });

        this.ws.on('close', (code, reason) => {
            this.connected = false;
            console.log(`[中台-仿真桥] 仿真层断开连接 (code=${code})`);
            this.emit('disconnected');
            this._scheduleReconnect();
        });
    }

    _scheduleReconnect() {
        if (this.reconnectAttempts >= this.maxReconnectAttempts) {
            console.error('[中台-仿真桥] 达到最大重连次数，停止重连');
            return;
        }
        
        this.reconnectAttempts++;
        const delay = this.reconnectDelay * Math.min(this.reconnectAttempts, 10);
        
        console.log(`[中台-仿真桥] ${delay}ms后重连 (尝试 ${this.reconnectAttempts}/${this.maxReconnectAttempts})`);
        
        setTimeout(() => {
            if (!this.connected) {
                this._connect();
            }
        }, delay);
    }

    _handleMessage(msg) {
        const timestamp = Date.now();
        const serverTs = msg.timestamp ? msg.timestamp * 1000 : timestamp;
        const latencyMs = Math.max(0, timestamp - serverTs);
        msg.latencyMs = latencyMs;

        switch (msg.type) {
            case 'terrain_data':
                this.terrainData = msg.data;
                console.log(`[中台-仿真桥] 收到地形数据: ${msg.data.resolution}x${msg.data.resolution}`);
                this.emit('terrain', msg.data);
                break;
                
            case 'simulation_state':
                this.latestState = msg.data;
                this.emit('state', {
                    data: msg.data,
                    latencyMs,
                    timestamp,
                    missionId: msg.mission_id
                });
                break;
                
            case 'mission_started':
                console.log(`[中台-仿真桥] 任务已启动: ${msg.data.mission_id}`);
                this.emit('mission_started', msg.data);
                break;
                
            case 'mission_completed':
                console.log(`[中台-仿真桥] 任务完成: ${msg.data.mission_id}, 冲击: ${(msg.data.impact_force/1000).toFixed(2)} kN`);
                this.emit('mission_completed', msg.data);
                break;
                
            case 'mission_reset':
                this.emit('mission_reset');
                break;
                
            case 'landing_site_added':
                this.emit('landing_site_added', msg.data);
                break;
                
            case 'pong':
                msg.roundTripMs = timestamp - (msg.client_timestamp ? msg.client_timestamp * 1000 : timestamp);
                this.emit('pong', msg);
                break;
                
            default:
                break;
        }

        this.emit('message', {
            ...msg,
            receivedAt: timestamp,
            latencyMs
        });
    }

    send(type, data = {}) {
        if (!this.connected || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
            return false;
        }
        
        try {
            this.ws.send(JSON.stringify({
                type,
                data,
                timestamp: Date.now() / 1000
            }));
            return true;
        } catch (e) {
            console.error(`[中台-仿真桥] 发送失败: ${e.message}`);
            return false;
        }
    }

    startMission(missionId, siteId) {
        return this.send('start_mission', { mission_id: missionId, site_id: siteId });
    }

    pauseMission() {
        return this.send('pause_mission');
    }

    resumeMission() {
        return this.send('resume_mission');
    }

    resetMission() {
        return this.send('reset_mission');
    }

    setSpeed(value) {
        return this.send('set_speed', { value });
    }

    addLandingSite(site) {
        return this.send('add_landing_site', site);
    }

    removeLandingSite(siteId) {
        return this.send('remove_landing_site', { site_id: siteId });
    }

    selectLandingSite(siteId) {
        return this.send('select_landing_site', { site_id: siteId });
    }

    requestTerrain() {
        return this.send('request_terrain');
    }

    requestState() {
        return this.send('request_state');
    }

    ping() {
        return this.send('ping');
    }

    getStatus() {
        return {
            connected: this.connected,
            reconnectAttempts: this.reconnectAttempts,
            hasTerrain: !!this.terrainData,
            hasState: !!this.latestState
        };
    }
}

module.exports = SimulationBridge;
