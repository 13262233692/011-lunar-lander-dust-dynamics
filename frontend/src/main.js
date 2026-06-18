import { io } from 'socket.io-client';
import LunarScene from './lunarScene.js';
import CesiumViewer from './cesiumViewer.js';

const SERVER_URL = `http://${window.location.hostname || 'localhost'}:3000`;

let socket;
let lunarScene;
let cesiumViewer;
let currentView = 'three';
let activeSiteId = null;
let sites = [];
let missions = [];
let terrainReady = false;
let simConnected = false;
let lastSimLatency = 0;
let lastStateUpdate = 0;
let riskMapBuilt = false;
let lastTaskPathKey = '';
let _failsafeReported = null;
let _replanReported = 0;

window.UIVisibility = { risk: true, taskPath: true };

function init() {
    const canvas = document.getElementById('threeCanvas');
    lunarScene = new LunarScene(canvas);
    lunarScene.buildLander();
    lunarScene.buildSoilParticles(6000);
    lunarScene.buildDustParticles(3000);
    lunarScene.start();

    cesiumViewer = new CesiumViewer('cesiumContainer');
    cesiumViewer.init().then(() => {
        sites.forEach(s => {
            cesiumViewer.addLandingSite(s, s.id === activeSiteId);
        });
    });

    connectSocket();
    bindUI();
    log('系统初始化完成，连接中台服务...', 'info');
}

function connectSocket() {
    socket = io(SERVER_URL, {
        transports: ['websocket', 'polling'],
        reconnection: true,
        reconnectionDelay: 1000,
        reconnectionDelayMax: 5000,
        timeout: 20000
    });

    socket.on('connect', () => {
        log(`✅ 中台服务连接成功 (${socket.id.substring(0, 8)})`, 'success');
        updateMissionStatus('待机中');
    });

    socket.on('disconnect', (reason) => {
        log(`❌ 中台服务断开: ${reason}`, 'error');
        simConnected = false;
        updateMissionStatus('连接中断');
    });

    socket.on('connect_error', (err) => {
        log(`⚠️ 中台连接错误: ${err.message}`, 'warning');
    });

    socket.on('system:init', (data) => {
        sites = data.sites || [];
        missions = data.missions || [];
        simConnected = data.status?.connected || false;
        
        renderLandingSites();
        
        if (data.activeMission) {
            activeSiteId = data.activeMission.siteId;
            updateActiveSiteUI();
        }
        
        if (simConnected) {
            log('✅ 仿真层服务已连接', 'success');
        } else {
            log('⏳ 等待仿真层服务启动...', 'warning');
        }
    });

    socket.on('sim:connected', () => {
        simConnected = true;
        log('✅ 仿真层服务连接成功', 'success');
    });

    socket.on('sim:disconnected', () => {
        simConnected = false;
        log('❌ 仿真层服务断开', 'error');
        updateMissionStatus('仿真离线');
    });

    socket.on('terrain:data', ({ data }) => {
        try {
            lunarScene.buildTerrain(data);
            terrainReady = true;
            log(`🌍 地形数据加载完成 (${data.resolution}x${data.resolution})`, 'success');
            
            sites.forEach(site => {
                lunarScene.addLandingSiteMarker(site, site.id === activeSiteId);
                cesiumViewer.addLandingSite(site, site.id === activeSiteId);
            });
        } catch (e) {
            console.error('地形构建失败:', e);
            log(`❌ 地形构建失败: ${e.message}`, 'error');
        }
    });

    socket.on('sim:state', ({ data, latencyMs, missionId, activeMission, taskgraph }) => {
        lastSimLatency = latencyMs || 0;
        lastStateUpdate = Date.now();

        lunarScene.updateFromSimState(data, latencyMs || 0);

        if (data.lander) {
            cesiumViewer.updateLanderPosition(
                data.lander.position?.[0] || 0,
                data.lander.altitude || 0,
                data.lander.position?.[2] || 0,
                data.lander.landed
            );
            updateTelemetryUI(data, latencyMs);
        }

        if (data.ai) {
            updateAIUI(data.ai);

            if (window.UIVisibility.risk && data.ai.risk_map?.grid) {
                if (!riskMapBuilt) {
                    lunarScene.buildRiskHeatmap(data.ai.risk_map);
                    riskMapBuilt = true;
                }
            }

            if (data.ai.failsafe) {
                lunarScene.updateFailsafeVisuals(data.ai.failsafe);
                const mode = data.ai.failsafe.current_mode;
                if (mode && mode !== _failsafeReported) {
                    _failsafeReported = mode;
                    const name = mode.replace(/_/g, ' ');
                    if (mode === 'NORMAL') log(`✅ 故障安全: ${name}`, 'info');
                    else if (mode === 'ATTITUDE_RECOVERY') log(`⚖️ 触发姿态恢复控制`, 'warning');
                    else if (mode === 'ABORT_AND_HOVER') log(`🛑 中止下降进入悬停`, 'warning');
                    else if (mode === 'GO_AROUND') log(`🔄 复飞执行中`, 'warning');
                    else if (mode === 'DIVERSION_LANDING') log(`↪️ 切换至备降点`, 'warning');
                    else if (mode === 'EMERGENCY_TOUCHDOWN') log(`⚠️ 紧急迫降!`, 'error');
                }
                const wof = data.ai.failsafe.waveoff_count;
                if (wof) document.getElementById('ai-waveoff').textContent = wof;
            }
        }

        if (taskgraph?.active_tasks?.length) {
            const tg = taskgraph;
            const active = tg.active_tasks[0];
            const key = `${active.id}:${(active.path || []).length}:${active.path_version || 0}`;
            if (window.UIVisibility.taskPath && active.path && key !== lastTaskPathKey) {
                lastTaskPathKey = key;
                lunarScene.buildTaskPath(active.path, active.replanning ? 0xffaa44 : 0x00ffaa);
            }
            const replan = tg.replanning_count || 0;
            if (replan > _replanReported) {
                const d = replan - _replanReported;
                for (let i = 0; i < d; i++) log(`🗺️ 任务路径动态重规划触发`, 'info');
                _replanReported = replan;
            }
            setText('tg-active', tg.nodes?.active ?? tg.active_tasks.length);
            setText('tg-done', tg.nodes?.completed ?? tg.completed_tasks ?? 0);
            setText('tg-replan', tg.replanning_count || 0);
        }

        if (activeMission) {
            updateMissionStatus(renderMissionStatus(activeMission.status, data));
        }
    });

    socket.on('mission:created', ({ mission }) => {
        missions = [mission, ...missions.filter(m => m.id !== mission.id)];
        log(`📋 任务已创建: ${mission.id.substring(0, 8)} → ${mission.siteName}`, 'info');
    });

    socket.on('mission:started', ({ data, mission }) => {
        log(`🚀 任务启动: ${data.mission_id?.substring(0, 8)} → ${mission?.siteName || ''}`, 'success');
        updateMissionStatus('着陆进行中', 'running');
        activeSiteId = data.site_id;
        updateActiveSiteUI();
        lunarScene.focusLander();
    });

    socket.on('mission:completed', ({ data, mission, stats }) => {
        const impactKn = (data.impact_force / 1000).toFixed(2);
        log(`✅ 任务完成! 冲击: ${impactKn} kN | 尘埃: ${data.dust_count} 粒子 | 土壤: ${data.soil_count} 粒子`, 'success');
        log(`⏱️ 着陆用时: ${data.landing_time?.toFixed(1)}s`, 'info');
        updateMissionStatus(`着陆完成 | 冲击 ${impactKn} kN`, 'completed');
    });

    socket.on('mission:paused', () => {
        updateMissionStatus('任务暂停', 'paused');
        log('⏸️ 任务暂停', 'warning');
    });

    socket.on('mission:resumed', () => {
        updateMissionStatus('任务继续', 'running');
        log('▶️ 任务继续', 'info');
    });

    socket.on('missions:reset', () => {
        cesiumViewer.reset();
        updateMissionStatus('待机中');
        log('🔄 任务已重置', 'info');
        riskMapBuilt = false;
        lastTaskPathKey = '';
        _failsafeReported = null;
        _replanReported = 0;
        lunarScene.clearTaskPath();
    });

    socket.on('site:added', ({ data, sites: newSites }) => {
        sites = newSites || [...sites.filter(s => s.id !== data.id), data];
        renderLandingSites();
        if (terrainReady) {
            lunarScene.addLandingSiteMarker(data, data.id === activeSiteId);
            cesiumViewer.addLandingSite(data, data.id === activeSiteId);
        }
        log(`📍 新增着陆点: ${data.name}`, 'info');
    });

    socket.on('error:message', ({ message }) => {
        log(`⚠️ ${message}`, 'warning');
    });

    socket.on('system:latency', ({ simLatencyMs, fps }) => {
        const el = document.getElementById('telem-latency');
        if (el) {
            const total = (simLatencyMs || 0) + (lastSimLatency || 0);
            el.textContent = `${Math.round(total)} ms`;
            el.style.color = total < 300 ? '#7fe08f' : total < 500 ? '#ffd480' : '#f07070';
        }
    });

    setInterval(() => {
        if (lastStateUpdate && Date.now() - lastStateUpdate > 3000 && simConnected) {
            socket.emit('state:request');
        }
    }, 1000);
}

function renderMissionStatus(status, data) {
    if (status === 'running' || status === 'pending') {
        if (data?.lander) {
            const alt = data.lander.altitude?.toFixed(1) || '?';
            const vel = Math.sqrt(
                (data.lander.velocity?.[0] || 0) ** 2 +
                (data.lander.velocity?.[1] || 0) ** 2 +
                (data.lander.velocity?.[2] || 0) ** 2
            ).toFixed(1);
            return `下降中 H=${alt}m V=${vel}m/s`;
        }
        return '着陆进行中';
    }
    if (status === 'completed') return '着陆成功';
    if (status === 'paused') return '任务暂停';
    if (status === 'failed') return '任务失败';
    return '待机中';
}

function updateTelemetryUI(data, latencyMs) {
    const lander = data.lander || {};
    const stats = data.stats || {};

    const velocity = Math.sqrt(
        (lander.velocity?.[0] || 0) ** 2 +
        (lander.velocity?.[1] || 0) ** 2 +
        (lander.velocity?.[2] || 0) ** 2
    );
    const accel = Math.sqrt(
        (lander.acceleration?.[0] || 0) ** 2 +
        (lander.acceleration?.[1] || 0) ** 2 +
        (lander.acceleration?.[2] || 0) ** 2
    );
    const attitude = Math.max(...(lander.attitude || [0, 0, 0]).map(Math.abs)) * 180 / Math.PI;

    setText('telem-altitude', `${(lander.altitude || 0).toFixed(2)} m`);
    setText('telem-velocity', `${velocity.toFixed(2)} m/s`);
    setText('telem-accel', `${accel.toFixed(2)} m/s²`);
    setText('telem-attitude', `${attitude.toFixed(1)}°`);
    setText('telem-fuel', `${(lander.fuel || 0).toFixed(1)}%`);
    
    const impactEl = document.getElementById('telem-impact');
    if (impactEl) {
        const impactKn = (lander.impact_force || 0) / 1000;
        impactEl.textContent = impactKn > 0 ? `${impactKn.toFixed(2)} kN` : '- kN';
        impactEl.style.color = impactKn > 15 ? '#f07070' : impactKn > 8 ? '#ffd480' : '#7fe08f';
    }
    
    setText('telem-dust', `${stats.dust_count || 0}`);
}

function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

function updateAIUI(ai) {
    if (ai.rl_policy) {
        const rp = ai.rl_policy;
        setText('ai-episode', rp.episode || '-');
        setText('ai-steps', rp.train_steps || '-');
        setText('ai-reward', typeof rp.avg_reward === 'number' ? rp.avg_reward.toFixed(3) : '-');
        setText('ai-epsilon', typeof rp.epsilon === 'number' ? rp.epsilon.toFixed(3) : '-');
    }

    const fsEl = document.getElementById('ai-failsafe');
    if (fsEl && ai.failsafe?.current_mode) {
        const mode = ai.failsafe.current_mode;
        const label = mode.replace(/_/g, ' ');
        fsEl.textContent = label;
        fsEl.className = 'status small';
        if (mode === 'EMERGENCY_TOUCHDOWN') fsEl.classList.add('danger');
        else if (['GO_AROUND', 'DIVERSION_LANDING'].includes(mode)) fsEl.classList.add('warn');
        else if (['ATTITUDE_RECOVERY', 'ABORT_AND_HOVER'].includes(mode)) fsEl.classList.add('warn');
    }

    const risk = ai.failsafe?.local_risk ?? 0;
    const meterFill = document.querySelector('#ai-riskmeter .riskmeter-fill');
    if (meterFill) meterFill.style.width = `${Math.min(100, risk * 100).toFixed(0)}%`;

    if (ai.coordination) {
        const cd = ai.coordination;
        const el = document.getElementById('coord-conflicts');
        if (el) {
            if (!cd.has_conflict) {
                el.textContent = '无冲突 ✓';
                el.style.color = '#7fe08f';
            } else {
                const ids = (cd.conflicts || []).map(c => c.lander_b).join(', ');
                el.textContent = `冲突! ${ids}`;
                el.style.color = '#f07070';
            }
        }
    }

    if (ai.taskgraph) {
        const tg = ai.taskgraph;
        setText('tg-active', tg.active_tasks || 0);
        setText('tg-done', tg.completed_tasks || 0);
        setText('tg-replan', tg.replanning_count || 0);
    }
}

function updateMissionStatus(text, type = '') {
    const el = document.getElementById('mission-status');
    if (!el) return;
    el.textContent = text;
    el.className = 'status ' + type;
}

function renderLandingSites() {
    const container = document.getElementById('landing-sites');
    if (!container) return;

    const sorted = [...sites].sort((a, b) => a.priority - b.priority);
    
    container.innerHTML = sorted.map(site => `
        <div class="site-item ${site.id === activeSiteId ? 'active' : ''}" data-id="${site.id}">
            <div class="site-info">
                <div class="site-name">#${site.priority} ${site.name}</div>
                <div class="site-coords">(${site.x?.toFixed(1)}, ${site.z?.toFixed(1)}) · H=${site.start_altitude || 100}m</div>
            </div>
            <div class="site-actions">
                <button class="btn-del" data-del="${site.id}" title="删除">✕</button>
            </div>
        </div>
    `).join('');

    container.querySelectorAll('.site-item').forEach(el => {
        el.addEventListener('click', (e) => {
            if (e.target.dataset.del) return;
            const siteId = el.dataset.id;
            const site = sites.find(s => s.id === siteId);
            if (!site) return;
            activeSiteId = siteId;
            updateActiveSiteUI();
            if (terrainReady) {
                lunarScene.setActiveLandingSite(siteId);
                lunarScene.flyToSite(site.x, site.z);
                cesiumViewer.setActiveLandingSite(siteId);
                cesiumViewer.flyTo(site.x, site.z);
            }
        });
    });

    container.querySelectorAll('[data-del]').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const siteId = btn.dataset.del;
            if (confirm(`确定删除着陆点 "${sites.find(s => s.id === siteId)?.name}"?`)) {
                socket.emit('site:remove', { siteId });
                sites = sites.filter(s => s.id !== siteId);
                if (terrainReady) {
                    lunarScene.removeLandingSiteMarker(siteId);
                    cesiumViewer.removeLandingSite(siteId);
                }
                if (activeSiteId === siteId) {
                    activeSiteId = sites[0]?.id || null;
                    updateActiveSiteUI();
                }
                renderLandingSites();
            }
        });
    });
}

function updateActiveSiteUI() {
    document.querySelectorAll('.site-item').forEach(el => {
        el.classList.toggle('active', el.dataset.id === activeSiteId);
    });
}

function bindUI() {
    document.getElementById('btn-start').addEventListener('click', () => {
        if (!activeSiteId) {
            log('⚠️ 请先选择一个着陆点', 'warning');
            return;
        }
        if (!simConnected) {
            log('⚠️ 仿真层服务尚未连接', 'warning');
            return;
        }
        socket.emit('mission:start', { siteId: activeSiteId });
    });

    document.getElementById('btn-pause').addEventListener('click', () => {
        const btn = document.getElementById('btn-pause');
        if (btn.dataset.state === 'paused') {
            socket.emit('mission:resume');
            btn.textContent = '暂停';
            btn.dataset.state = '';
        } else {
            socket.emit('mission:pause');
            btn.textContent = '继续';
            btn.dataset.state = 'paused';
        }
    });

    document.getElementById('btn-reset').addEventListener('click', () => {
        socket.emit('mission:reset');
        document.getElementById('btn-pause').textContent = '暂停';
        document.getElementById('btn-pause').dataset.state = '';
    });

    const speedSlider = document.getElementById('speed-slider');
    const speedValue = document.getElementById('speed-value');
    speedSlider.addEventListener('input', () => {
        const v = parseFloat(speedSlider.value);
        speedValue.textContent = v.toFixed(1) + 'x';
        socket.emit('simulation:speed', { value: v });
    });

    document.getElementById('btn-add-site').addEventListener('click', showAddSiteModal);

    document.getElementById('btn-view-three').addEventListener('click', () => {
        setViewMode('three');
    });

    document.getElementById('btn-view-cesium').addEventListener('click', () => {
        setViewMode('cesium');
    });

    document.getElementById('btn-view-split').addEventListener('click', () => {
        setViewMode('split');
    });

    document.getElementById('toggle-risk').addEventListener('change', (e) => {
        window.UIVisibility.risk = e.target.checked;
        if (lunarScene.riskHeatmapMesh) lunarScene.riskHeatmapMesh.visible = window.UIVisibility.risk;
        if (lunarScene.riskMarkerGroup) lunarScene.riskMarkerGroup.visible = window.UIVisibility.risk;
    });
    document.getElementById('toggle-taskpath').addEventListener('change', (e) => {
        window.UIVisibility.taskPath = e.target.checked;
        if (lunarScene.taskPathLine) lunarScene.taskPathLine.visible = window.UIVisibility.taskPath;
        if (lunarScene.taskPathStart) lunarScene.taskPathStart.visible = window.UIVisibility.taskPath;
        if (lunarScene.taskPathEnd) lunarScene.taskPathEnd.visible = window.UIVisibility.taskPath;
    });
}

function setViewMode(mode) {
    currentView = mode;
    const app = document.getElementById('app');
    const threeCanvas = document.getElementById('threeCanvas');

    document.querySelectorAll('#view-toggle button').forEach(b => b.classList.remove('active'));
    document.getElementById(`btn-view-${mode === 'three' ? 'three' : mode === 'cesium' ? 'cesium' : 'split'}`).classList.add('active');

    app.classList.toggle('split-view', mode === 'split');

    if (mode === 'three') {
        threeCanvas.style.display = 'block';
        cesiumViewer.showVisible(false);
        threeCanvas.style.width = '100%';
        const w = window.innerWidth;
        lunarScene.renderer.setSize(w, window.innerHeight);
        lunarScene.camera.aspect = w / window.innerHeight;
        lunarScene.camera.updateProjectionMatrix();
    } else if (mode === 'cesium') {
        threeCanvas.style.display = 'none';
        cesiumViewer.showVisible(true);
    } else {
        threeCanvas.style.display = 'block';
        threeCanvas.style.width = '50%';
        cesiumViewer.showVisible(true);
        const w = window.innerWidth / 2;
        lunarScene.renderer.setSize(w, window.innerHeight);
        lunarScene.camera.aspect = w / window.innerHeight;
        lunarScene.camera.updateProjectionMatrix();
    }
}

function showAddSiteModal() {
    const overlay = document.createElement('div');
    overlay.className = 'modal-overlay';
    overlay.innerHTML = `
        <div class="modal">
            <h3>📍 新增着陆点</h3>
            <div class="form-group">
                <label>名称</label>
                <input type="text" id="site-name" placeholder="着陆点名称" value="着陆点 ${sites.length + 1}" />
            </div>
            <div class="form-group">
                <label>X 坐标 (-48 ~ 48)</label>
                <input type="number" id="site-x" min="-48" max="48" step="0.5" value="${(Math.random() * 60 - 30).toFixed(1)}" />
            </div>
            <div class="form-group">
                <label>Z 坐标 (-48 ~ 48)</label>
                <input type="number" id="site-z" min="-48" max="48" step="0.5" value="${(Math.random() * 60 - 30).toFixed(1)}" />
            </div>
            <div class="form-group">
                <label>初始高度 (米)</label>
                <input type="number" id="site-alt" min="30" max="500" step="10" value="120" />
            </div>
            <div class="form-group">
                <label>优先级 (1=最高)</label>
                <input type="number" id="site-priority" min="1" max="10" step="1" value="${sites.length + 1}" />
            </div>
            <div class="modal-actions">
                <button id="site-cancel">取消</button>
                <button class="primary" id="site-confirm">确认添加</button>
            </div>
        </div>
    `;
    document.body.appendChild(overlay);

    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) overlay.remove();
    });
    document.getElementById('site-cancel').addEventListener('click', () => overlay.remove());
    document.getElementById('site-confirm').addEventListener('click', () => {
        const name = document.getElementById('site-name').value.trim() || `着陆点 ${sites.length + 1}`;
        const x = parseFloat(document.getElementById('site-x').value) || 0;
        const z = parseFloat(document.getElementById('site-z').value) || 0;
        const alt = parseFloat(document.getElementById('site-alt').value) || 100;
        const priority = parseInt(document.getElementById('site-priority').value) || sites.length + 1;

        const siteData = { name, x, z, start_altitude: alt, priority };
        socket.emit('site:add', siteData);

        if (terrainReady) {
            const site = { ...siteData, id: `site_${Date.now()}` };
            sites.push(site);
            lunarScene.addLandingSiteMarker(site, false);
            cesiumViewer.addLandingSite(site, false);
        }

        overlay.remove();
    });
}

function log(message, type = 'info') {
    const logEl = document.getElementById('mission-log');
    if (!logEl) return;
    
    const now = new Date();
    const time = now.toTimeString().substring(0, 8);
    
    const entry = document.createElement('div');
    entry.className = `log-entry log-${type}`;
    entry.innerHTML = `<span class="log-time">[${time}]</span>${message}`;
    
    logEl.insertBefore(entry, logEl.firstChild);
    
    while (logEl.children.length > 100) {
        logEl.removeChild(logEl.lastChild);
    }
}

window.addEventListener('DOMContentLoaded', init);
window.addEventListener('load', () => {
    setTimeout(() => {
        if (!terrainReady && socket?.connected) {
            socket.emit('terrain:request');
        }
    }, 1500);
});

export default { socket, lunarScene, cesiumViewer };
