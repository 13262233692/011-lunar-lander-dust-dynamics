const EventEmitter = require('events');
const { v4: uuidv4 } = require('uuid');

class MissionScheduler extends EventEmitter {
    constructor(simBridge) {
        super();
        this.simBridge = simBridge;
        this.missions = new Map();
        this.landingSites = new Map();
        this.activeMissionId = null;
        this.queue = [];
        this.history = [];
        this._initDefaultSites();
    }

    _initDefaultSites() {
        const defaults = [
            {
                name: '静海着陆点 Alpha',
                x: 0,
                z: 0,
                start_altitude: 100,
                priority: 1,
                description: '经典训练区域，地形相对平坦'
            },
            {
                name: '风暴洋着陆点 Beta',
                x: -22,
                z: 18,
                start_altitude: 120,
                priority: 2,
                description: '西侧撞击坑密集区'
            },
            {
                name: '雨海着陆点 Gamma',
                x: 28,
                z: -15,
                start_altitude: 150,
                priority: 3,
                description: '高地斜坡地带，挑战性地形'
            }
        ];

        defaults.forEach((site, idx) => {
            const id = `site_default_${idx + 1}`;
            this.landingSites.set(id, {
                id,
                ...site,
                createdAt: new Date().toISOString()
            });
        });
    }

    getAllSites() {
        return Array.from(this.landingSites.values());
    }

    getSite(siteId) {
        return this.landingSites.get(siteId);
    }

    addSite(siteData) {
        const id = siteData.id || `site_${Date.now()}`;
        const site = {
            id,
            name: siteData.name || `着陆点 ${this.landingSites.size + 1}`,
            x: parseFloat(siteData.x) || 0,
            z: parseFloat(siteData.z) || 0,
            start_altitude: parseFloat(siteData.start_altitude) || 100,
            priority: parseInt(siteData.priority) || this.landingSites.size + 1,
            description: siteData.description || '',
            createdAt: new Date().toISOString()
        };
        this.landingSites.set(id, site);
        
        this.simBridge.addLandingSite(site);
        this.emit('site_added', site);
        
        return site;
    }

    removeSite(siteId) {
        const site = this.landingSites.get(siteId);
        if (!site) return false;
        
        const hasMission = Array.from(this.missions.values()).some(
            m => m.siteId === siteId && m.status !== 'completed' && m.status !== 'failed'
        );
        if (hasMission) {
            throw new Error('该着陆点存在未完成任务，无法删除');
        }
        
        this.landingSites.delete(siteId);
        this.simBridge.removeLandingSite(siteId);
        this.emit('site_removed', siteId);
        return true;
    }

    createMission(siteId, options = {}) {
        const site = this.landingSites.get(siteId);
        if (!site) {
            throw new Error(`着陆点不存在: ${siteId}`);
        }

        const id = options.missionId || uuidv4();
        const mission = {
            id,
            siteId,
            siteName: site.name,
            status: 'pending',
            priority: options.priority || site.priority,
            createdAt: new Date().toISOString(),
            startedAt: null,
            completedAt: null,
            telemetry: [],
            result: null
        };

        this.missions.set(id, mission);
        this._addToQueue(mission);
        
        this.emit('mission_created', mission);
        return mission;
    }

    _addToQueue(mission) {
        this.queue.push(mission.id);
        this.queue.sort((a, b) => {
            const ma = this.missions.get(a);
            const mb = this.missions.get(b);
            return (mb?.priority || 0) - (ma?.priority || 0);
        });
        this._checkQueue();
    }

    _checkQueue() {
        if (this.activeMissionId) return;
        if (this.queue.length === 0) return;

        const nextId = this.queue.shift();
        const mission = this.missions.get(nextId);
        if (!mission) {
            this._checkQueue();
            return;
        }

        this._executeMission(mission);
    }

    _executeMission(mission) {
        mission.status = 'running';
        mission.startedAt = new Date().toISOString();
        this.activeMissionId = mission.id;
        
        console.log(`[任务调度] 执行任务 ${mission.id} -> ${mission.siteName}`);
        
        this.simBridge.selectLandingSite(mission.siteId);
        setTimeout(() => {
            this.simBridge.startMission(mission.id, mission.siteId);
        }, 100);
        
        this.emit('mission_started', mission);
    }

    onMissionCompleted(data) {
        const mission = this.missions.get(data.mission_id);
        if (!mission) return;

        mission.status = 'completed';
        mission.completedAt = new Date().toISOString();
        mission.result = {
            impactForce: data.impact_force,
            dustCount: data.dust_count,
            soilCount: data.soil_count,
            landingTime: data.landing_time
        };

        this.history.push({
            missionId: mission.id,
            siteId: mission.siteId,
            siteName: mission.siteName,
            completedAt: mission.completedAt,
            result: mission.result
        });

        this.activeMissionId = null;
        this.emit('mission_completed', mission);
        this._checkQueue();
    }

    onMissionFailed(missionId, reason) {
        const mission = this.missions.get(missionId);
        if (!mission) return;

        mission.status = 'failed';
        mission.completedAt = new Date().toISOString();
        mission.result = { error: reason };
        this.activeMissionId = null;
        this.emit('mission_failed', mission);
        this._checkQueue();
    }

    pauseActiveMission() {
        if (!this.activeMissionId) return false;
        const mission = this.missions.get(this.activeMissionId);
        if (mission && mission.status === 'running') {
            mission.status = 'paused';
            this.simBridge.pauseMission();
            this.emit('mission_paused', mission);
            return true;
        }
        return false;
    }

    resumeActiveMission() {
        if (!this.activeMissionId) return false;
        const mission = this.missions.get(this.activeMissionId);
        if (mission && mission.status === 'paused') {
            mission.status = 'running';
            this.simBridge.resumeMission();
            this.emit('mission_resumed', mission);
            return true;
        }
        return false;
    }

    resetAll() {
        this.simBridge.resetMission();
        this.activeMissionId = null;
        this.queue = [];
        
        Array.from(this.missions.values()).forEach(m => {
            if (m.status === 'running' || m.status === 'paused' || m.status === 'pending') {
                m.status = 'cancelled';
                m.completedAt = new Date().toISOString();
            }
        });
        
        this.emit('all_reset');
    }

    setSimulationSpeed(speed) {
        this.simBridge.setSpeed(speed);
    }

    addTelemetry(missionId, state, latencyMs) {
        const mission = this.missions.get(missionId);
        if (!mission) return;

        const telem = {
            t: Date.now(),
            altitude: state.lander?.altitude ?? 0,
            velocity: Math.sqrt(
                (state.lander?.velocity?.[0] || 0) ** 2 +
                (state.lander?.velocity?.[1] || 0) ** 2 +
                (state.lander?.velocity?.[2] || 0) ** 2
            ),
            acceleration: Math.sqrt(
                (state.lander?.acceleration?.[0] || 0) ** 2 +
                (state.lander?.acceleration?.[1] || 0) ** 2 +
                (state.lander?.acceleration?.[2] || 0) ** 2
            ),
            fuel: state.lander?.fuel ?? 0,
            attitude: state.lander?.attitude?.[0] || 0,
            impactForce: state.lander?.impact_force || 0,
            dustCount: state.stats?.dust_count || 0,
            latencyMs
        };

        if (mission.telemetry.length < 2000) {
            mission.telemetry.push(telem);
        } else {
            mission.telemetry.shift();
            mission.telemetry.push(telem);
        }
    }

    getActiveMission() {
        return this.activeMissionId ? this.missions.get(this.activeMissionId) : null;
    }

    getMission(missionId) {
        return this.missions.get(missionId);
    }

    getAllMissions() {
        return Array.from(this.missions.values()).reverse();
    }

    getQueue() {
        return this.queue.map(id => this.missions.get(id)).filter(Boolean);
    }

    getHistory() {
        return [...this.history].reverse();
    }

    getStats() {
        const completed = Array.from(this.missions.values()).filter(m => m.status === 'completed');
        const avgImpact = completed.length > 0
            ? completed.reduce((s, m) => s + (m.result?.impactForce || 0), 0) / completed.length
            : 0;
        const avgDust = completed.length > 0
            ? completed.reduce((s, m) => s + (m.result?.dustCount || 0), 0) / completed.length
            : 0;

        return {
            totalMissions: this.missions.size,
            completed: completed.length,
            running: this.activeMissionId ? 1 : 0,
            pending: this.queue.length,
            failed: Array.from(this.missions.values()).filter(m => m.status === 'failed').length,
            avgImpactForce: avgImpact,
            avgDustCount: Math.floor(avgDust),
            sitesCount: this.landingSites.size
        };
    }
}

module.exports = MissionScheduler;
