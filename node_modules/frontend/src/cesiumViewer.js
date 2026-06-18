class CesiumViewer {
    constructor(containerId) {
        this.containerId = containerId;
        this.viewer = null;
        this.initialized = false;
        this.landingSiteEntities = [];
        this.landerEntity = null;
        this.trailEntity = null;
        this.trailPositions = [];
        this.impactZone = null;
        this.activeSiteId = null;
    }

    async init() {
        if (this.initialized) return;

        try {
            if (typeof Cesium === 'undefined') {
                await this._loadCesium();
            }
        } catch (e) {
            console.warn('Cesium加载失败，使用备用模式');
            this._buildFallbackViewer();
            return;
        }

        try {
            Cesium.Ion.defaultAccessToken = '';
            
            const container = document.getElementById(this.containerId);
            
            this.viewer = new Cesium.Viewer(this.containerId, {
                animation: false,
                timeline: false,
                baseLayerPicker: false,
                geocoder: false,
                homeButton: false,
                sceneModePicker: false,
                navigationHelpButton: false,
                fullscreenButton: false,
                infoBox: false,
                selectionIndicator: false,
                shouldAnimate: true,
                imageryProvider: this._createLunarImagery()
            });

            this.viewer.scene.globe.enableLighting = true;
            this.viewer.scene.globe.baseColor = Cesium.Color.fromCssColorString('#a89a88');
            this.viewer.scene.skyAtmosphere.show = false;
            this.viewer.scene.fog.enabled = false;
            this.viewer.scene.backgroundColor = Cesium.Color.BLACK;
            this.viewer.scene.globe.showGroundAtmosphere = false;
            
            const ellipsoid = new Cesium.Ellipsoid(1737400.0, 1737400.0, 1737400.0);
            this.viewer.scene.globe.ellipsoid = ellipsoid;
            
            this._buildLunarMapOverlay();

            this.viewer.camera.flyHome(0);
            this.viewer.camera.flyTo({
                destination: Cesium.Cartesian3.fromDegrees(0, 15, 5000000),
                duration: 0
            });

            this.initialized = true;
            console.log('[Cesium] 月球视图初始化完成');
            
        } catch (e) {
            console.warn('[Cesium] 初始化失败，使用备用视图:', e.message);
            this._buildFallbackViewer();
        }
    }

    async _loadCesium() {
        return new Promise((resolve, reject) => {
            if (typeof Cesium !== 'undefined') {
                resolve();
                return;
            }

            const cssLink = document.createElement('link');
            cssLink.rel = 'stylesheet';
            cssLink.href = 'https://cdn.jsdelivr.net/npm/cesium@1.114/Build/Cesium/Widgets/widgets.css';
            document.head.appendChild(cssLink);

            const script = document.createElement('script');
            script.src = 'https://cdn.jsdelivr.net/npm/cesium@1.114/Build/Cesium/Cesium.js';
            script.onload = () => resolve();
            script.onerror = () => reject(new Error('Cesium加载失败'));
            document.head.appendChild(script);

            setTimeout(() => {
                if (typeof Cesium === 'undefined') {
                    reject(new Error('Cesium加载超时'));
                }
            }, 15000);
        });
    }

    _createLunarImagery() {
        const canvas = document.createElement('canvas');
        canvas.width = 2048;
        canvas.height = 1024;
        const ctx = canvas.getContext('2d');
        
        const grd = ctx.createLinearGradient(0, 0, 2048, 1024);
        grd.addColorStop(0, '#8b7f6a');
        grd.addColorStop(0.5, '#a89a88');
        grd.addColorStop(1, '#7a6e5a');
        ctx.fillStyle = grd;
        ctx.fillRect(0, 0, 2048, 1024);

        const mariaRegions = [
            { x: 400, y: 480, rx: 180, ry: 120, color: '#6b5a4a', rot: 0.2 },
            { x: 800, y: 420, rx: 140, ry: 100, color: '#655545', rot: -0.1 },
            { x: 1200, y: 560, rx: 200, ry: 130, color: '#6e5d4d', rot: 0.15 },
            { x: 600, y: 700, rx: 100, ry: 70, color: '#706050', rot: -0.3 },
            { x: 1450, y: 400, rx: 120, ry: 85, color: '#685848', rot: 0.4 },
            { x: 300, y: 280, rx: 70, ry: 50, color: '#726252', rot: 0.1 },
            { x: 1700, y: 650, rx: 90, ry: 65, color: '#6a5a4a', rot: -0.2 },
            { x: 1000, y: 220, rx: 80, ry: 55, color: '#746454', rot: 0.25 }
        ];

        mariaRegions.forEach(m => {
            ctx.save();
            ctx.translate(m.x, m.y);
            ctx.rotate(m.rot);
            const grad = ctx.createRadialGradient(0, 0, 10, 0, 0, Math.max(m.rx, m.ry));
            grad.addColorStop(0, m.color);
            grad.addColorStop(0.8, m.color);
            grad.addColorStop(1, '#a89a88');
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.ellipse(0, 0, m.rx, m.ry, 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
        });

        for (let i = 0; i < 600; i++) {
            const x = Math.random() * 2048;
            const y = Math.random() * 1024;
            const r = 2 + Math.random() * 15;
            const shade = 0.7 + Math.random() * 0.3;
            
            ctx.save();
            ctx.globalAlpha = 0.35 + Math.random() * 0.25;
            const rimGrad = ctx.createRadialGradient(x, y, 0, x, y, r);
            rimGrad.addColorStop(0, `rgba(60,50,40,${0.5 * shade})`);
            rimGrad.addColorStop(0.85, `rgba(120,105,90,${0.2 * shade})`);
            rimGrad.addColorStop(1, 'rgba(168,154,136,0)');
            ctx.fillStyle = rimGrad;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
        }

        for (let i = 0; i < 200; i++) {
            const x = Math.random() * 2048;
            const y = Math.random() * 1024;
            const r = 4 + Math.random() * 18;
            
            ctx.save();
            ctx.globalAlpha = 0.15 + Math.random() * 0.2;
            ctx.strokeStyle = '#e8dcc8';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(x - r * 0.25, y - r * 0.25, r * 0.75, Math.PI * 0.2, Math.PI * 0.8);
            ctx.stroke();
            ctx.restore();
        }

        const tex = new Cesium.CanvasImageryProvider({
            canvas,
            tilingScheme: new Cesium.EquirectangularTilingScheme({
                ellipsoid: new Cesium.Ellipsoid(1737400.0, 1737400.0, 1737400.0)
            })
        });
        
        return tex;
    }

    _buildLunarMapOverlay() {
        if (!this.viewer) return;

        const lonLatData = [
            { name: '静海 (Mare Tranquillitatis)', lon: 23.5, lat: 8.5, type: 'mare', importance: 1 },
            { name: '风暴洋 (Oceanus Procellarum)', lon: -58, lat: -10, type: 'mare', importance: 1 },
            { name: '雨海 (Mare Imbrium)', lon: -15, lat: 32.8, type: 'mare', importance: 1 },
            { name: '危海 (Mare Crisium)', lon: 59.1, lat: 17.0, type: 'mare', importance: 2 },
            { name: '丰富海 (Mare Fecunditatis)', lon: 51.7, lat: -7.8, type: 'mare', importance: 2 },
            { name: '酒海 (Mare Nectaris)', lon: 34.5, lat: -15.2, type: 'mare', importance: 2 },
            { name: '湿海 (Mare Humorum)', lon: -38.6, lat: -24.4, type: 'mare', importance: 3 },
            { name: '云海 (Mare Nubium)', lon: -16.7, lat: -21.4, type: 'mare', importance: 3 },
            { name: '第谷环形山 (Tycho)', lon: -11.36, lat: -43.31, type: 'crater', importance: 1 },
            { name: '哥白尼环形山 (Copernicus)', lon: -20.08, lat: 9.62, type: 'crater', importance: 1 },
            { name: '开普勒环形山 (Kepler)', lon: -38, lat: 8.1, type: 'crater', importance: 2 },
            { name: '阿里斯塔克斯 (Aristarchus)', lon: -47.4, lat: 23.7, type: 'crater', importance: 2 },
            { name: '柏拉图 (Plato)', lon: -9.4, lat: 51.6, type: 'crater', importance: 3 }
        ];

        lonLatData.forEach(feature => {
            const isMare = feature.type === 'mare';
            const isHigh = feature.importance === 1;
            
            if (isMare && feature.importance <= 2) {
                try {
                    this.viewer.entities.add({
                        position: Cesium.Cartesian3.fromDegrees(feature.lon, feature.lat, 0),
                        name: feature.name,
                        ellipse: {
                            semiMinorAxis: 200000 * feature.importance,
                            semiMajorAxis: 320000 * feature.importance,
                            material: Cesium.Color.fromCssColorString('#6b5a4a').withAlpha(0.45),
                            height: 0,
                            rotation: Math.random() * 0.6 - 0.3
                        }
                    });
                } catch (e) {}
            }

            if (!isMare || isHigh) {
                try {
                    const craterColor = feature.type === 'crater'
                        ? Cesium.Color.fromCssColorString('#5a4a3a')
                        : Cesium.Color.fromCssColorString('#4a6080');
                    
                    this.viewer.entities.add({
                        position: Cesium.Cartesian3.fromDegrees(feature.lon, feature.lat, 0),
                        name: feature.name,
                        ellipse: {
                            semiMinorAxis: isHigh ? 50000 : 30000,
                            semiMajorAxis: isHigh ? 50000 : 30000,
                            material: craterColor.withAlpha(0.5),
                            outline: true,
                            outlineColor: Cesium.Color.fromCssColorString('#c0b098').withAlpha(0.35),
                            outlineWidth: 1,
                            height: 0
                        }
                    });
                } catch (e) {}
            }

            if (isHigh) {
                try {
                    this.viewer.entities.add({
                        position: Cesium.Cartesian3.fromDegrees(feature.lon, feature.lat, 15000),
                        label: {
                            text: feature.name,
                            font: `bold ${isHigh ? 15 : 12}px "Segoe UI", sans-serif`,
                            fillColor: feature.type === 'crater'
                                ? Cesium.Color.fromCssColorString('#ffcc88')
                                : Cesium.Color.fromCssColorString('#a8d0ff'),
                            outlineColor: Cesium.Color.BLACK,
                            outlineWidth: 2.5,
                            style: Cesium.LabelStyle.FILL_AND_OUTLINE,
                            verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
                            pixelOffset: new Cesium.Cartesian2(0, -8),
                            scale: 1.0,
                            disableDepthTestDistance: Number.POSITIVE_INFINITY
                        }
                    });
                } catch (e) {}
            }
        });

        try {
            const graticule = [];
            for (let lon = -180; lon <= 180; lon += 30) {
                const positions = [];
                for (let lat = -90; lat <= 90; lat += 5) {
                    positions.push(lon, lat);
                }
                graticule.push(positions);
            }
            for (let lat = -90; lat <= 90; lat += 30) {
                const positions = [];
                for (let lon = -180; lon <= 180; lon += 5) {
                    positions.push(lon, lat);
                }
                graticule.push(positions);
            }
            
            graticule.forEach(line => {
                try {
                    this.viewer.entities.add({
                        polyline: {
                            positions: Cesium.Cartesian3.fromDegreesArray(line),
                            width: 0.5,
                            material: Cesium.Color.fromCssColorString('#506070').withAlpha(0.15),
                            arcType: Cesium.ArcType.GEODESIC
                        }
                    });
                } catch (e) {}
            });
        } catch (e) {}
    }

    _buildFallbackViewer() {
        const container = document.getElementById(this.containerId);
        if (!container) return;
        
        container.innerHTML = `
            <div style="width:100%;height:100%;background:radial-gradient(ellipse at 30% 40%, #2a2018 0%, #0a0806 100%);display:flex;align-items:center;justify-content:center;flex-direction:column;gap:20px;">
                <div style="position:relative;width:420px;height:420px;">
                    <div style="position:absolute;width:100%;height:100%;border-radius:50%;background:radial-gradient(circle at 32% 32%, #c0a88a 0%, #a89a88 25%, #7a6e5a 55%, #4a3e2e 90%, #1a140e 100%);box-shadow:0 0 100px rgba(168,154,136,0.25), inset -40px -60px 120px rgba(0,0,0,0.75);"></div>
                    <div style="position:absolute;width:80px;height:60px;left:20%;top:38%;border-radius:50%;background:rgba(90,70,50,0.55);filter:blur(6px);transform:rotate(12deg);"></div>
                    <div style="position:absolute;width:65px;height:45px;left:50%;top:32%;border-radius:50%;background:rgba(85,65,45,0.5);filter:blur(5px);transform:rotate(-6deg);"></div>
                    <div style="position:absolute;width:90px;height:65px;left:65%;top:50%;border-radius:50%;background:rgba(95,75,55,0.55);filter:blur(7px);transform:rotate(9deg);"></div>
                    <div style="position:absolute;width:18px;height:18px;left:40%;top:55%;border-radius:50%;background:radial-gradient(circle at 35% 35%, #705840, #302010);box-shadow:inset 2px 3px 6px rgba(0,0,0,0.7);"></div>
                    <div style="position:absolute;width:22px;height:22px;left:58%;top:40%;border-radius:50%;background:radial-gradient(circle at 35% 35%, #68503a, #28180a);box-shadow:inset 2px 3px 6px rgba(0,0,0,0.7);"></div>
                    <div style="position:absolute;width:12px;height:12px;left:72%;top:65%;border-radius:50%;background:radial-gradient(circle at 35% 35%, #68503a, #28180a);box-shadow:inset 2px 3px 6px rgba(0,0,0,0.7);"></div>
                    <div id="fallback-sites" style="position:absolute;inset:0;"></div>
                    <div id="fallback-lander" style="position:absolute;width:18px;height:18px;left:45%;top:46%;transform:translate(-50%,-50%);">
                        <div style="width:100%;height:100%;background:#4aa8ff;border-radius:50%;box-shadow:0 0 20px #4aa8ff,0 0 40px #2563eb;animation:landerPulse 2s ease-in-out infinite;"></div>
                    </div>
                </div>
                <div style="color:#8ab8e8;font-size:13px;opacity:0.8;text-align:center;max-width:480px;">
                    🌙 月球全局可视化视图<br/>
                    <span style="font-size:11px;opacity:0.7;">Cesium Globe (备用渲染模式)</span>
                </div>
            </div>
        `;

        this.fallbackContainer = document.getElementById('fallback-sites');
        this.landerFallback = document.getElementById('fallback-lander');
        
        const style = document.createElement('style');
        style.textContent = `
            @keyframes landerPulse {
                0%,100% { transform: scale(1); opacity: 1; }
                50% { transform: scale(1.3); opacity: 0.7; }
            }
            @keyframes sitePulse {
                0%,100% { box-shadow: 0 0 8px currentColor; }
                50% { box-shadow: 0 0 18px currentColor; }
            }
            .fb-site { position:absolute;width:12px;height:12px;border-radius:50%;transform:translate(-50%,-50%);border:2px solid;animation:sitePulse 2.5s ease-in-out infinite; }
            .fb-site.active { width:18px;height:18px;border-width:3px; }
            .fb-site-label { position:absolute;transform:translate(12px,-50%);font-size:11px;white-space:nowrap;padding:2px 7px;border-radius:3px;background:rgba(10,15,25,0.8);border:1px solid rgba(100,160,220,0.3); }
            .fb-site.active .fb-site-label { background: rgba(29,78,216,0.9);border-color:#4aa8ff; }
        `;
        document.head.appendChild(style);

        this.initialized = true;
        this.fallbackMode = true;
    }

    addLandingSite(site, isActive = false) {
        const lon = this._siteXToLon(site.x);
        const lat = this._siteZToLat(site.z);
        
        if (this.fallbackMode) {
            this._addFallbackSite(site, lon, lat, isActive);
            return;
        }
        
        if (!this.viewer) return;

        this.removeLandingSite(site.id);

        const color = isActive ? Cesium.Color.fromCssColorString('#4aa8ff') : Cesium.Color.fromCssColorString('#ffc060');
        const height = 80000;

        try {
            const entity = this.viewer.entities.add({
                id: `site_${site.id}`,
                name: site.name,
                position: Cesium.Cartesian3.fromDegrees(lon, lat, height),
                point: {
                    pixelSize: isActive ? 16 : 10,
                    color: color,
                    outlineColor: Cesium.Color.WHITE,
                    outlineWidth: 2,
                    heightReference: Cesium.HeightReference.NONE,
                    disableDepthTestDistance: Number.POSITIVE_INFINITY
                },
                label: {
                    text: `#${site.priority} ${site.name}`,
                    font: 'bold 13px "Segoe UI", sans-serif',
                    fillColor: isActive ? Cesium.Color.fromCssColorString('#dbeafe') : Cesium.Color.fromCssColorString('#ffe8c0'),
                    outlineColor: Cesium.Color.BLACK,
                    outlineWidth: 2.5,
                    style: Cesium.LabelStyle.FILL_AND_OUTLINE,
                    pixelOffset: new Cesium.Cartesian2(0, -20),
                    showBackground: true,
                    backgroundColor: isActive
                        ? Cesium.Color.fromCssColorString('#1d4ed8').withAlpha(0.85)
                        : Cesium.Color.fromCssColorString('#1a1208').withAlpha(0.8),
                    backgroundPadding: new Cesium.Cartesian2(8, 4),
                    disableDepthTestDistance: Number.POSITIVE_INFINITY
                },
                ellipsoid: {
                    radii: new Cesium.Cartesian3(25000, 25000, 8000),
                    material: color.withAlpha(0.18),
                    outline: true,
                    outlineColor: color.withAlpha(0.6),
                    outlineWidth: 1.5
                }
            });

            this.landingSiteEntities.push({ id: site.id, entity });
        } catch (e) {}
    }

    _addFallbackSite(site, lon, lat, isActive) {
        if (!this.fallbackContainer) return;

        const x = ((lon + 180) / 360) * 420;
        const y = ((90 - lat) / 180) * 420;

        const existing = this.fallbackContainer.querySelector(`[data-site="${site.id}"]`);
        if (existing) existing.remove();

        const div = document.createElement('div');
        div.className = 'fb-site' + (isActive ? ' active' : '');
        div.dataset.site = site.id;
        div.style.left = x + 'px';
        div.style.top = y + 'px';
        div.style.color = isActive ? '#4aa8ff' : '#ffc060';
        div.style.borderColor = 'currentColor';
        div.style.background = isActive ? 'rgba(74,168,255,0.4)' : 'rgba(255,192,96,0.3)';
        div.innerHTML = `<span class="fb-site-label" style="color:${isActive ? '#dbeafe' : '#ffe8c0'};">#${site.priority} ${site.name}</span>`;
        this.fallbackContainer.appendChild(div);
    }

    setActiveLandingSite(siteId) {
        this.activeSiteId = siteId;
        
        if (this.fallbackMode) {
            this.fallbackContainer?.querySelectorAll('.fb-site').forEach(el => {
                const isActive = el.dataset.site === siteId;
                el.classList.toggle('active', isActive);
                el.style.color = isActive ? '#4aa8ff' : '#ffc060';
                el.style.background = isActive ? 'rgba(74,168,255,0.4)' : 'rgba(255,192,96,0.3)';
            });
            return;
        }

        if (!this.viewer) return;

        this.landingSiteEntities.forEach(({ id, entity }) => {
            const isActive = id === siteId;
            if (entity.point) {
                entity.point.pixelSize = isActive ? 16 : 10;
                entity.point.color = isActive
                    ? Cesium.Color.fromCssColorString('#4aa8ff')
                    : Cesium.Color.fromCssColorString('#ffc060');
            }
            if (entity.label) {
                entity.label.fillColor = isActive
                    ? Cesium.Color.fromCssColorString('#dbeafe')
                    : Cesium.Color.fromCssColorString('#ffe8c0');
                entity.label.backgroundColor = isActive
                    ? Cesium.Color.fromCssColorString('#1d4ed8').withAlpha(0.85)
                    : Cesium.Color.fromCssColorString('#1a1208').withAlpha(0.8);
            }
            if (entity.ellipsoid) {
                const color = isActive
                    ? Cesium.Color.fromCssColorString('#4aa8ff')
                    : Cesium.Color.fromCssColorString('#ffc060');
                entity.ellipsoid.material = color.withAlpha(0.18);
                entity.ellipsoid.outlineColor = color.withAlpha(0.6);
            }
        });
    }

    removeLandingSite(siteId) {
        if (this.fallbackMode) {
            this.fallbackContainer?.querySelector(`[data-site="${siteId}"]`)?.remove();
            return;
        }

        if (!this.viewer) return;
        
        try {
            this.viewer.entities.removeById(`site_${siteId}`);
        } catch (e) {}
        
        this.landingSiteEntities = this.landingSiteEntities.filter(s => s.id !== siteId);
    }

    updateLanderPosition(x, y, z, landed = false) {
        const lon = this._siteXToLon(x);
        const lat = this._siteZToLat(z);
        const altitude = Math.max(0, y) * 1800 + 20000;

        if (this.fallbackMode) {
            if (this.landerFallback) {
                const fx = ((lon + 180) / 360) * 420;
                const fy = ((90 - lat) / 180) * 420;
                this.landerFallback.style.left = fx + 'px';
                this.landerFallback.style.top = fy + 'px';
                const dot = this.landerFallback.querySelector('div');
                if (dot) {
                    dot.style.background = landed ? '#4ade80' : '#4aa8ff';
                    dot.style.boxShadow = landed
                        ? '0 0 20px #4ade80, 0 0 40px #16a34a'
                        : '0 0 20px #4aa8ff, 0 0 40px #2563eb';
                }
            }
            return;
        }

        if (!this.viewer) return;

        if (!this.landerEntity) {
            try {
                this.landerEntity = this.viewer.entities.add({
                    id: 'lander_entity',
                    name: 'Lunar Lander',
                    position: Cesium.Cartesian3.fromDegrees(lon, lat, altitude),
                    point: {
                        pixelSize: 14,
                        color: Cesium.Color.fromCssColorString('#4aa8ff'),
                        outlineColor: Cesium.Color.WHITE,
                        outlineWidth: 2.5,
                        disableDepthTestDistance: Number.POSITIVE_INFINITY
                    },
                    label: {
                        text: '🛰️ 探测器',
                        font: 'bold 14px "Segoe UI", sans-serif',
                        fillColor: Cesium.Color.fromCssColorString('#dbeafe'),
                        outlineColor: Cesium.Color.BLACK,
                        outlineWidth: 2.5,
                        style: Cesium.LabelStyle.FILL_AND_OUTLINE,
                        pixelOffset: new Cesium.Cartesian2(0, -22),
                        showBackground: true,
                        backgroundColor: Cesium.Color.fromCssColorString('#1d4ed8').withAlpha(0.85),
                        backgroundPadding: new Cesium.Cartesian2(8, 4),
                        disableDepthTestDistance: Number.POSITIVE_INFINITY
                    },
                    path: {
                        show: true,
                        leadTime: 0,
                        trailTime: 1200,
                        width: 3,
                        resolution: 1,
                        material: new Cesium.PolylineGlowMaterialProperty({
                            glowPower: 0.35,
                            color: Cesium.Color.fromCssColorString('#4aa8ff').withAlpha(0.9)
                        })
                    }
                });
            } catch (e) {}
        }

        if (this.landerEntity) {
            try {
                const start = Cesium.JulianDate.now();
                const stop = Cesium.JulianDate.addSeconds(start, 0.1, new Cesium.JulianDate());
                
                const property = new Cesium.SampledPositionProperty();
                property.setInterpolationOptions({
                    interpolationDegree: 2,
                    interpolationAlgorithm: Cesium.HermitePolynomialApproximation
                });
                
                property.addSample(start, Cesium.Cartesian3.fromDegrees(lon, lat, altitude));
                property.addSample(stop, Cesium.Cartesian3.fromDegrees(lon, lat, altitude));
                
                this.landerEntity.position = property;
                this.landerEntity.availability = new Cesium.TimeIntervalCollection([
                    new Cesium.TimeInterval({ start, stop })
                ]);

                if (this.landerEntity.point) {
                    this.landerEntity.point.color = landed
                        ? Cesium.Color.fromCssColorString('#4ade80')
                        : Cesium.Color.fromCssColorString('#4aa8ff');
                }
                if (this.landerEntity.label) {
                    this.landerEntity.label.text = landed ? '✅ 已着陆' : '🛰️ 探测器';
                    this.landerEntity.label.fillColor = landed
                        ? Cesium.Color.fromCssColorString('#dcfce7')
                        : Cesium.Color.fromCssColorString('#dbeafe');
                    this.landerEntity.label.backgroundColor = landed
                        ? Cesium.Color.fromCssColorString('#15803d').withAlpha(0.85)
                        : Cesium.Color.fromCssColorString('#1d4ed8').withAlpha(0.85);
                }

                if (landed && !this.impactZone) {
                    this.impactZone = this.viewer.entities.add({
                        position: Cesium.Cartesian3.fromDegrees(lon, lat, 1000),
                        ellipse: {
                            semiMinorAxis: 45000,
                            semiMajorAxis: 45000,
                            material: Cesium.Color.fromCssColorString('#f59e0b').withAlpha(0.1),
                            outline: true,
                            outlineColor: Cesium.Color.fromCssColorString('#f59e0b').withAlpha(0.5),
                            outlineWidth: 1.5
                        }
                    });
                }
            } catch (e) {}
        }
    }

    flyTo(x, z) {
        if (this.fallbackMode) return;
        const lon = this._siteXToLon(x);
        const lat = this._siteZToLat(z);
        if (!this.viewer) return;
        
        try {
            this.viewer.camera.flyTo({
                destination: Cesium.Cartesian3.fromDegrees(lon, lat + 25, 600000),
                orientation: {
                    heading: Cesium.Math.toRadians(0),
                    pitch: Cesium.Math.toRadians(-50),
                    roll: 0.0
                },
                duration: 2
            });
        } catch (e) {}
    }

    showVisible(visible) {
        const container = document.getElementById(this.containerId);
        if (container) {
            container.style.display = visible ? 'block' : 'none';
        }
    }

    _siteXToLon(x) {
        return 23.5 + (x / 50) * 12;
    }

    _siteZToLat(z) {
        return 8.5 + (z / 50) * -8;
    }

    reset() {
        if (this.impactZone && this.viewer) {
            try {
                this.viewer.entities.remove(this.impactZone);
            } catch (e) {}
            this.impactZone = null;
        }
        if (this.landerEntity && this.viewer) {
            try {
                this.viewer.entities.remove(this.landerEntity);
            } catch (e) {}
            this.landerEntity = null;
        }
        this.trailPositions = [];
    }
}

export default CesiumViewer;
