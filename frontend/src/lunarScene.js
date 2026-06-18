import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

class LunarScene {
    constructor(canvas) {
        this.canvas = canvas;
        this.scene = new THREE.Scene();
        this.scene.background = new THREE.Color(0x020408);
        this.scene.fog = null;

        this.camera = new THREE.PerspectiveCamera(
            55,
            window.innerWidth / window.innerHeight,
            0.1,
            2000
        );
        this.camera.position.set(28, 22, 38);
        this.camera.lookAt(0, 0, 0);

        this.renderer = new THREE.WebGLRenderer({
            canvas,
            antialias: true,
            alpha: true,
            powerPreference: 'high-performance'
        });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.setSize(window.innerWidth, window.innerHeight);
        this.renderer.shadowMap.enabled = true;
        this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
        this.renderer.toneMappingExposure = 1.1;

        this.controls = new OrbitControls(this.camera, canvas);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.08;
        this.controls.minDistance = 3;
        this.controls.maxDistance = 250;
        this.controls.maxPolarAngle = Math.PI / 2 - 0.02;
        this.controls.target.set(0, 2, 0);

        this.terrainMesh = null;
        this.landerMesh = null;
        this.soilPoints = null;
        this.dustPoints = null;
        this.thrustFlame = null;
        this.landingSiteMarkers = [];
        this.landingPad = null;

        this._setupLights();
        this._setupSky();
        this._setupGrid();
        this._bindResize();

        this.clock = new THREE.Clock();
        this.frameId = null;

        this.simState = null;
        this.stateBuffer = [];
        this.MAX_BUFFER = 30;
        this.BUFFER_DELAY_TARGET = 0.08;
        this.renderSimTime = 0;
        this.lastRenderSimTime = 0;
        this.clientStartTime = performance.now() / 1000;
        this.latestServerSimTime = 0;
        this.lastNetworkLatency = 0;

        this.displayedLanderPos = new THREE.Vector3();
        this.displayedLanderRot = new THREE.Euler();

        this.dr_lander = {
            pos: new THREE.Vector3(),
            vel: new THREE.Vector3(),
            acc: new THREE.Vector3(),
            jerk: new THREE.Vector3(),
            attitude: new THREE.Vector3(),
            angularVel: new THREE.Vector3()
        };
        this.prevPredictedPos = new THREE.Vector3();
        this.predictionHorizon = 0;
        this.lerpSpeed = 0.25;
    }

    _setupLights() {
        const ambient = new THREE.AmbientLight(0x404858, 0.35);
        this.scene.add(ambient);

        const sun = new THREE.DirectionalLight(0xfff4e0, 1.8);
        sun.position.set(60, 80, 40);
        sun.castShadow = true;
        sun.shadow.mapSize.set(2048, 2048);
        sun.shadow.camera.near = 0.5;
        sun.shadow.camera.far = 300;
        sun.shadow.camera.left = -80;
        sun.shadow.camera.right = 80;
        sun.shadow.camera.top = 80;
        sun.shadow.camera.bottom = -80;
        sun.shadow.bias = -0.0003;
        sun.shadow.normalBias = 0.02;
        this.scene.add(sun);
        this.sunLight = sun;

        const fillLight = new THREE.DirectionalLight(0x5080c0, 0.25);
        fillLight.position.set(-40, 25, -30);
        this.scene.add(fillLight);

        const rimLight = new THREE.DirectionalLight(0x8080a0, 0.15);
        rimLight.position.set(0, 10, -50);
        this.scene.add(rimLight);
    }

    _setupSky() {
        const starsGeo = new THREE.BufferGeometry();
        const starCount = 4000;
        const positions = new Float32Array(starCount * 3);
        const colors = new Float32Array(starCount * 3);
        const sizes = new Float32Array(starCount);

        for (let i = 0; i < starCount; i++) {
            const r = 900 + Math.random() * 300;
            const theta = Math.random() * Math.PI * 2;
            const phi = Math.acos(2 * Math.random() - 1) * 0.5;
            
            positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
            positions[i * 3 + 1] = r * Math.cos(phi) + 80;
            positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);

            const t = Math.random();
            const hue = 0.58 + t * 0.1;
            const color = new THREE.Color().setHSL(hue, 0.3, 0.75 + Math.random() * 0.25);
            colors[i * 3] = color.r;
            colors[i * 3 + 1] = color.g;
            colors[i * 3 + 2] = color.b;

            sizes[i] = 0.8 + Math.random() * 2.4;
        }

        starsGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        starsGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        starsGeo.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

        const starsMat = new THREE.PointsMaterial({
            size: 1.8,
            vertexColors: true,
            transparent: true,
            opacity: 0.9,
            sizeAttenuation: true,
            depthWrite: false
        });

        const stars = new THREE.Points(starsGeo, starsMat);
        this.scene.add(stars);
        this.stars = stars;

        const earthGeo = new THREE.SphereGeometry(14, 64, 64);
        const earthCanvas = document.createElement('canvas');
        earthCanvas.width = 512;
        earthCanvas.height = 256;
        const ectx = earthCanvas.getContext('2d');
        
        const grd = ectx.createLinearGradient(0, 0, 512, 256);
        grd.addColorStop(0, '#1a4a8a');
        grd.addColorStop(0.3, '#2d7abf');
        grd.addColorStop(0.5, '#3d8fd4');
        grd.addColorStop(0.7, '#2d7abf');
        grd.addColorStop(1, '#1a4a8a');
        ectx.fillStyle = grd;
        ectx.fillRect(0, 0, 512, 256);
        
        ectx.fillStyle = '#3da860';
        [[60,70,120,80],[200,50,100,120],[320,90,110,70],[120,170,70,50],[280,160,90,60]].forEach(([x,y,w,h]) => {
            ectx.globalAlpha = 0.7 + Math.random() * 0.3;
            ectx.beginPath();
            ectx.ellipse(x, y, w, h, Math.random() * 0.6, 0, Math.PI * 2);
            ectx.fill();
        });
        ectx.globalAlpha = 1;
        
        ectx.fillStyle = 'rgba(255,255,255,0.15)';
        for (let i = 0; i < 30; i++) {
            ectx.beginPath();
            ectx.ellipse(
                Math.random() * 512, Math.random() * 256,
                15 + Math.random() * 40, 6 + Math.random() * 15,
                Math.random() * Math.PI, 0, Math.PI * 2
            );
            ectx.fill();
        }

        const earthTex = new THREE.CanvasTexture(earthCanvas);
        earthTex.colorSpace = THREE.SRGBColorSpace;
        const earthMat = new THREE.MeshBasicMaterial({ map: earthTex });
        const earth = new THREE.Mesh(earthGeo, earthMat);
        earth.position.set(-350, 220, -500);
        this.scene.add(earth);
        this.earth = earth;
    }

    _setupGrid() {
        const grid = new THREE.GridHelper(100, 50, 0x2a3a55, 0x182235);
        grid.position.y = 0.002;
        this.scene.add(grid);
    }

    buildTerrain(terrainData) {
        if (this.terrainMesh) {
            this.scene.remove(this.terrainMesh);
            this.terrainMesh.geometry.dispose();
            this.terrainMesh.material.dispose();
        }
        if (this.landingPad) {
            this.scene.remove(this.landingPad);
        }

        const { heights, x: xRange, y: yRange, resolution } = terrainData;
        
        const geo = new THREE.PlaneGeometry(100, 100, resolution - 1, resolution - 1);
        geo.rotateX(-Math.PI / 2);

        const positions = geo.attributes.position.array;
        const colors = new Float32Array(positions.length);
        
        const minH = Math.min(...heights.flat());
        const maxH = Math.max(...heights.flat());

        for (let iy = 0; iy < resolution; iy++) {
            for (let ix = 0; ix < resolution; ix++) {
                const idx = (iy * resolution + ix) * 3;
                const h = heights[iy][ix];
                positions[idx + 1] = h;

                const t = (h - minH) / (maxH - minH + 1e-6);
                let r, g, b;
                
                if (t < 0.15) {
                    r = 0.48 + t * 0.5; g = 0.43 + t * 0.5; b = 0.38 + t * 0.5;
                } else if (t < 0.5) {
                    const lt = (t - 0.15) / 0.35;
                    r = 0.56 + lt * 0.12; g = 0.51 + lt * 0.1; b = 0.46 + lt * 0.08;
                } else if (t < 0.85) {
                    const lt = (t - 0.5) / 0.35;
                    r = 0.68 + lt * 0.06; g = 0.63 + lt * 0.05; b = 0.56 + lt * 0.05;
                } else {
                    const lt = (t - 0.85) / 0.15;
                    r = 0.74 + lt * 0.12; g = 0.68 + lt * 0.12; b = 0.61 + lt * 0.12;
                }
                
                const noise = (Math.sin(ix * 0.8) * Math.cos(iy * 0.7)) * 0.02;
                colors[idx] = r + noise;
                colors[idx + 1] = g + noise;
                colors[idx + 2] = b + noise;
            }
        }

        geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geo.computeVertexNormals();

        const mat = new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.98,
            metalness: 0.02,
            flatShading: false
        });

        this.terrainMesh = new THREE.Mesh(geo, mat);
        this.terrainMesh.receiveShadow = true;
        this.terrainMesh.castShadow = false;
        this.scene.add(this.terrainMesh);

        this.terrainData = terrainData;
        this._buildLandingPad();

        this.starAtlas = null;
    }

    _buildLandingPad() {
        const padGeo = new THREE.CircleGeometry(6, 64);
        padGeo.rotateX(-Math.PI / 2);
        
        const padMat = new THREE.MeshStandardMaterial({
            color: 0x304050,
            roughness: 0.7,
            metalness: 0.3,
            transparent: true,
            opacity: 0.85
        });
        this.landingPad = new THREE.Mesh(padGeo, padMat);
        this.landingPad.position.y = this._getTerrainHeightAt(0, 0) + 0.02;
        this.landingPad.receiveShadow = true;
        this.scene.add(this.landingPad);

        const ringGeo = new THREE.RingGeometry(5.2, 5.5, 64);
        ringGeo.rotateX(-Math.PI / 2);
        const ringMat = new THREE.MeshBasicMaterial({
            color: 0x4aa8ff,
            transparent: true,
            opacity: 0.6,
            side: THREE.DoubleSide
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.y = this.landingPad.position.y + 0.01;
        this.landingPad.add(ring);

        for (let i = 0; i < 8; i++) {
            const angle = (i / 8) * Math.PI * 2;
            const markerGeo = new THREE.ConeGeometry(0.25, 0.6, 4);
            const markerMat = new THREE.MeshStandardMaterial({
                color: i === 0 ? 0xff6060 : 0xffc060,
                emissive: i === 0 ? 0x602020 : 0x604020,
                roughness: 0.5,
                metalness: 0.2
            });
            const marker = new THREE.Mesh(markerGeo, markerMat);
            marker.position.set(
                Math.cos(angle) * 4.8,
                0.31,
                Math.sin(angle) * 4.8
            );
            marker.rotation.y = -angle;
            this.landingPad.add(marker);
        }
    }

    _getTerrainHeightAt(x, z) {
        if (!this.terrainData) return 0;
        const { heights, resolution } = this.terrainData;
        const ix = Math.round(((x + 50) / 100) * (resolution - 1));
        const iy = Math.round(((z + 50) / 100) * (resolution - 1));
        const cx = Math.max(0, Math.min(resolution - 1, ix));
        const cy = Math.max(0, Math.min(resolution - 1, iy));
        return heights[cy][cx];
    }

    buildLander() {
        if (this.landerMesh) {
            this.scene.remove(this.landerMesh);
        }

        const group = new THREE.Group();
        const bodyMat = new THREE.MeshStandardMaterial({
            color: 0xd4c8a0,
            roughness: 0.45,
            metalness: 0.65
        });
        const darkMat = new THREE.MeshStandardMaterial({
            color: 0x505060,
            roughness: 0.55,
            metalness: 0.45
        });
        const goldMat = new THREE.MeshStandardMaterial({
            color: 0xffc070,
            roughness: 0.3,
            metalness: 0.85,
            emissive: 0x301800
        });

        const bodyGeo = new THREE.CylinderGeometry(1.1, 1.6, 1.8, 16);
        const body = new THREE.Mesh(bodyGeo, bodyMat);
        body.position.y = 1.1;
        body.castShadow = true;
        group.add(body);

        const topGeo = new THREE.CylinderGeometry(0.7, 1.1, 0.8, 16);
        const top = new THREE.Mesh(topGeo, bodyMat);
        top.position.y = 2.4;
        top.castShadow = true;
        group.add(top);

        const dishGeo = new THREE.SphereGeometry(0.6, 24, 16, 0, Math.PI * 2, 0, Math.PI / 2);
        const dish = new THREE.Mesh(dishGeo, goldMat);
        dish.position.y = 3.1;
        dish.castShadow = true;
        group.add(dish);

        const antennaGeo = new THREE.CylinderGeometry(0.03, 0.03, 1.2, 8);
        const antenna = new THREE.Mesh(antennaGeo, darkMat);
        antenna.position.set(0.8, 2.9, 0);
        antenna.castShadow = true;
        group.add(antenna);

        const ballGeo = new THREE.SphereGeometry(0.09, 12, 12);
        const ball = new THREE.Mesh(ballGeo, new THREE.MeshStandardMaterial({
            color: 0xff3030,
            emissive: 0x801010,
            roughness: 0.3
        }));
        ball.position.set(0.8, 3.55, 0);
        group.add(ball);

        const legAngles = [Math.PI / 4, 3 * Math.PI / 4, 5 * Math.PI / 4, 7 * Math.PI / 4];
        legAngles.forEach(angle => {
            const legGroup = new THREE.Group();
            
            const upperGeo = new THREE.CylinderGeometry(0.08, 0.1, 1.2, 8);
            const upper = new THREE.Mesh(upperGeo, darkMat);
            upper.position.set(0.5, -0.2, 0);
            upper.rotation.z = Math.PI / 4;
            upper.castShadow = true;
            legGroup.add(upper);

            const lowerGeo = new THREE.CylinderGeometry(0.06, 0.08, 1.0, 8);
            const lower = new THREE.Mesh(lowerGeo, darkMat);
            lower.position.set(1.2, -0.6, 0);
            lower.rotation.z = Math.PI / 8;
            lower.castShadow = true;
            legGroup.add(lower);

            const footGeo = new THREE.CylinderGeometry(0.3, 0.35, 0.1, 12);
            const foot = new THREE.Mesh(footGeo, bodyMat);
            foot.position.set(1.5, -1.05, 0);
            foot.castShadow = true;
            legGroup.add(foot);

            const padGeo = new THREE.BoxGeometry(0.7, 0.03, 0.7);
            const pad = new THREE.Mesh(padGeo, goldMat);
            pad.position.set(1.5, -1.12, 0);
            legGroup.add(pad);

            legGroup.rotation.y = angle;
            group.add(legGroup);
        });

        const thrusterGeo = new THREE.CylinderGeometry(0.5, 0.7, 0.4, 16);
        const thruster = new THREE.Mesh(thrusterGeo, darkMat);
        thruster.position.y = 0.1;
        thruster.castShadow = true;
        group.add(thruster);

        const nozzleGeo = new THREE.CylinderGeometry(0.25, 0.5, 0.5, 16);
        const nozzle = new THREE.Mesh(nozzleGeo, goldMat);
        nozzle.position.y = -0.35;
        nozzle.castShadow = true;
        group.add(nozzle);

        const windowGeo = new THREE.SphereGeometry(0.5, 20, 16, -0.2, 1.6, 0.6, 1.0);
        const windowMat = new THREE.MeshStandardMaterial({
            color: 0x203050,
            roughness: 0.15,
            metalness: 0.8,
            emissive: 0x102030
        });
        [-0.7, 0.7].forEach(x => {
            const win = new THREE.Mesh(windowGeo, windowMat);
            win.position.set(x, 1.9, 0.4);
            win.rotation.y = x > 0 ? -0.5 : 0.5;
            win.castShadow = true;
            group.add(win);
        });

        this.thrustFlame = this._createThrustFlame();
        this.thrustFlame.position.y = -0.5;
        this.thrustFlame.visible = false;
        group.add(this.thrustFlame);

        this.landerMesh = group;
        this.displayedLanderPos.set(0, 100, 0);
        this.landerMesh.position.copy(this.displayedLanderPos);
        this.scene.add(this.landerMesh);
    }

    _createThrustFlame() {
        const group = new THREE.Group();
        const height = 3.0;
        const segments = 20;
        
        for (let i = 0; i < segments; i++) {
            const t = i / segments;
            const r = 0.5 * (1 - t * 0.85);
            const ringGeo = new THREE.RingGeometry(r * 0.92, r, 24);
            ringGeo.rotateX(-Math.PI / 2);
            const hue = 0.08 + t * 0.12;
            const alpha = 0.85 * (1 - t * 0.92);
            const color = new THREE.Color().setHSL(hue, 1.0, 0.55 - t * 0.15);
            
            const ringMat = new THREE.MeshBasicMaterial({
                color,
                transparent: true,
                opacity: alpha,
                side: THREE.DoubleSide,
                depthWrite: false,
                blending: THREE.AdditiveBlending
            });
            
            const ring = new THREE.Mesh(ringGeo, ringMat);
            ring.position.y = -t * height;
            ring.userData = { t, baseR: r };
            group.add(ring);
        }

        const coreGeo = new THREE.CylinderGeometry(0.08, 0.25, height * 0.7, 12, 1, true);
        const coreMat = new THREE.MeshBasicMaterial({
            color: 0xffffd0,
            transparent: true,
            opacity: 0.7,
            side: THREE.DoubleSide,
            depthWrite: false,
            blending: THREE.AdditiveBlending
        });
        const core = new THREE.Mesh(coreGeo, coreMat);
        core.position.y = -height * 0.35;
        group.add(core);

        return group;
    }

    buildSoilParticles(count) {
        if (this.soilPoints) {
            this.scene.remove(this.soilPoints);
            this.soilPoints.geometry.dispose();
            this.soilPoints.material.dispose();
        }

        const geo = new THREE.BufferGeometry();
        const positions = new Float32Array(count * 3);
        const colors = new Float32Array(count * 3);
        const sizes = new Float32Array(count);

        for (let i = 0; i < count; i++) {
            positions[i * 3 + 1] = -1000;
            const g = 0.58 + Math.random() * 0.12;
            colors[i * 3] = g + 0.08;
            colors[i * 3 + 1] = g + 0.04;
            colors[i * 3 + 2] = g - 0.02;
            sizes[i] = 0.06;
        }

        geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geo.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

        const sprite = this._createParticleTexture(0x726658);
        const mat = new THREE.PointsMaterial({
            size: 0.08,
            vertexColors: true,
            map: sprite,
            transparent: true,
            depthWrite: false,
            opacity: 0.9,
            alphaTest: 0.01,
            sizeAttenuation: true
        });

        this.soilPoints = new THREE.Points(geo, mat);
        this.scene.add(this.soilPoints);
    }

    buildDustParticles(maxCount) {
        if (this.dustPoints) {
            this.scene.remove(this.dustPoints);
            this.dustPoints.geometry.dispose();
            this.dustPoints.material.dispose();
        }

        const geo = new THREE.BufferGeometry();
        const positions = new Float32Array(maxCount * 3);
        const alphas = new Float32Array(maxCount);
        const sizes = new Float32Array(maxCount);

        for (let i = 0; i < maxCount; i++) {
            positions[i * 3 + 1] = -10000;
            alphas[i] = 0;
            sizes[i] = 0.04;
        }

        geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geo.setAttribute('alpha', new THREE.BufferAttribute(alphas, 1));
        geo.setAttribute('size', new THREE.BufferAttribute(sizes, 1));

        const sprite = this._createParticleTexture(0xc8b898);
        
        const mat = new THREE.ShaderMaterial({
            uniforms: {
                pointTexture: { value: sprite }
            },
            vertexShader: `
                attribute float alpha;
                attribute float size;
                varying float vAlpha;
                void main() {
                    vAlpha = alpha;
                    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
                    gl_PointSize = size * (400.0 / -mvPosition.z);
                    gl_Position = projectionMatrix * mvPosition;
                }
            `,
            fragmentShader: `
                uniform sampler2D pointTexture;
                varying float vAlpha;
                void main() {
                    vec4 texColor = texture2D(pointTexture, gl_PointCoord);
                    if (texColor.a < 0.02) discard;
                    gl_FragColor = vec4(texColor.rgb, texColor.a * vAlpha);
                }
            `,
            transparent: true,
            depthWrite: false,
            blending: THREE.NormalBlending
        });

        this.dustPoints = new THREE.Points(geo, mat);
        this.dustPoints.userData.maxCount = maxCount;
        this.scene.add(this.dustPoints);
    }

    _createParticleTexture(baseColor) {
        const size = 64;
        const canvas = document.createElement('canvas');
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext('2d');
        const color = new THREE.Color(baseColor);

        const grad = ctx.createRadialGradient(
            size / 2, size / 2, 0,
            size / 2, size / 2, size / 2
        );
        grad.addColorStop(0, `rgba(${color.r*255|0},${color.g*255|0},${color.b*255|0},1)`);
        grad.addColorStop(0.3, `rgba(${color.r*255|0},${color.g*255|0},${color.b*255|0},0.9)`);
        grad.addColorStop(0.7, `rgba(${color.r*255|0},${color.g*255|0},${color.b*255|0},0.4)`);
        grad.addColorStop(1, 'rgba(0,0,0,0)');

        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, size, size);

        return new THREE.CanvasTexture(canvas);
    }

    addLandingSiteMarker(site, isActive = false) {
        const existing = this.landingSiteMarkers.find(m => m.userData.siteId === site.id);
        if (existing) {
            this._updateMarkerColor(existing, isActive);
            return existing;
        }

        const group = new THREE.Group();
        group.userData.siteId = site.id;

        const baseY = this._getTerrainHeightAt(site.x, site.z);

        const poleGeo = new THREE.CylinderGeometry(0.04, 0.04, 4, 8);
        const poleMat = new THREE.MeshStandardMaterial({
            color: isActive ? 0x4aa8ff : 0x808080,
            roughness: 0.5,
            metalness: 0.4,
            emissive: isActive ? 0x102040 : 0x000000
        });
        const pole = new THREE.Mesh(poleGeo, poleMat);
        pole.position.y = baseY + 2;
        pole.castShadow = true;
        group.add(pole);

        const flagGeo = new THREE.PlaneGeometry(1.2, 0.7);
        const flagCanvas = document.createElement('canvas');
        flagCanvas.width = 128;
        flagCanvas.height = 80;
        const fctx = flagCanvas.getContext('2d');
        
        fctx.fillStyle = isActive ? '#1d4ed8' : '#4a4a4a';
        fctx.fillRect(0, 0, 128, 80);
        fctx.fillStyle = isActive ? '#60a5fa' : '#808080';
        fctx.fillRect(6, 6, 116, 68);
        
        fctx.fillStyle = '#fff';
        fctx.font = 'bold 18px sans-serif';
        fctx.textAlign = 'center';
        fctx.fillText(String(site.priority || '●'), 64, 35);
        fctx.font = '10px sans-serif';
        fctx.fillStyle = isActive ? '#dbeafe' : '#c0c0c0';
        fctx.fillText(site.name.substring(0, 8), 64, 55);
        fctx.fillText(`(${site.x.toFixed(0)}, ${site.z.toFixed(0)})`, 64, 70);

        const flagTex = new THREE.CanvasTexture(flagCanvas);
        flagTex.colorSpace = THREE.SRGBColorSpace;
        const flagMat = new THREE.MeshStandardMaterial({
            map: flagTex,
            side: THREE.DoubleSide,
            roughness: 0.7,
            metalness: 0.1
        });
        const flag = new THREE.Mesh(flagGeo, flagMat);
        flag.position.set(0.62, baseY + 3.6, 0);
        flag.castShadow = true;
        group.add(flag);

        const ringGeo = new THREE.RingGeometry(1.5, 1.8, 32);
        ringGeo.rotateX(-Math.PI / 2);
        const ringMat = new THREE.MeshBasicMaterial({
            color: isActive ? 0x4aa8ff : 0x808080,
            transparent: true,
            opacity: 0.5,
            side: THREE.DoubleSide
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.y = baseY + 0.03;
        group.add(ring);

        const labelGeo = new THREE.PlaneGeometry(2.5, 0.6);
        const labelCanvas = document.createElement('canvas');
        labelCanvas.width = 256;
        labelCanvas.height = 64;
        const lctx = labelCanvas.getContext('2d');
        lctx.fillStyle = isActive ? 'rgba(29,78,216,0.85)' : 'rgba(60,60,60,0.8)';
        lctx.beginPath();
        lctx.roundRect(0, 0, 256, 64, 10);
        lctx.fill();
        lctx.strokeStyle = isActive ? '#60a5fa' : '#888';
        lctx.lineWidth = 2;
        lctx.stroke();
        lctx.fillStyle = '#fff';
        lctx.font = 'bold 22px sans-serif';
        lctx.textAlign = 'center';
        lctx.fillText(site.name, 128, 40);

        const labelTex = new THREE.CanvasTexture(labelCanvas);
        labelTex.colorSpace = THREE.SRGBColorSpace;
        const labelMat = new THREE.MeshBasicMaterial({
            map: labelTex,
            transparent: true,
            depthTest: false
        });
        const label = new THREE.Mesh(labelGeo, labelMat);
        label.position.y = baseY + 4.8;
        label.renderOrder = 999;
        group.add(label);
        group.userData.label = label;

        group.position.set(site.x, 0, site.z);
        group.userData.active = isActive;

        this.landingSiteMarkers.push(group);
        this.scene.add(group);
        return group;
    }

    _updateMarkerColor(marker, isActive) {
        marker.userData.active = isActive;
        const color = isActive ? 0x4aa8ff : 0x808080;
        marker.traverse(obj => {
            if (obj.isMesh) {
                if (obj.geometry.type === 'CylinderGeometry') {
                    obj.material.color.setHex(color);
                    obj.material.emissive?.setHex(isActive ? 0x102040 : 0x000000);
                }
                if (obj.geometry.type === 'RingGeometry') {
                    obj.material.color.setHex(color);
                    obj.material.opacity = isActive ? 0.55 : 0.35;
                }
            }
        });
    }

    removeLandingSiteMarker(siteId) {
        const idx = this.landingSiteMarkers.findIndex(m => m.userData.siteId === siteId);
        if (idx >= 0) {
            const marker = this.landingSiteMarkers[idx];
            this.scene.remove(marker);
            marker.traverse(obj => {
                if (obj.geometry) obj.geometry.dispose?.();
                if (obj.material) {
                    if (Array.isArray(obj.material)) {
                        obj.material.forEach(m => {
                            m.map?.dispose?.();
                            m.dispose?.();
                        });
                    } else {
                        obj.material.map?.dispose?.();
                        obj.material.dispose?.();
                    }
                }
            });
            this.landingSiteMarkers.splice(idx, 1);
        }
    }

    setActiveLandingSite(siteId) {
        this.landingSiteMarkers.forEach(m => {
            this._updateMarkerColor(m, m.userData.siteId === siteId);
        });
    }

    updateFromSimState(state, networkLatencyMs = 0) {
        if (!state) return;

        const simTime = state.time;
        const bufferEntry = {
            t: simTime,
            networkLatency: networkLatencyMs / 1000,
            state: JSON.parse(JSON.stringify(state))
        };

        this.stateBuffer.push(bufferEntry);
        this.stateBuffer.sort((a, b) => a.t - b.t);

        while (this.stateBuffer.length > this.MAX_BUFFER) {
            this.stateBuffer.shift();
        }

        if (this.latestServerSimTime === 0 && this.stateBuffer.length >= 2) {
            this.renderSimTime = this.stateBuffer[0].t + this.BUFFER_DELAY_TARGET;
        }

        this.latestServerSimTime = Math.max(this.latestServerSimTime, simTime);
        this.lastNetworkLatency = networkLatencyMs;
        this.simState = state;
    }

    _interpolateState(s0, s1, f) {
        const out = JSON.parse(JSON.stringify(s0));
        out.time = s0.t !== undefined ? s0.t + (s1.t - s0.t) * f : s0.time + (s1.time - s0.time) * f;

        if (s0.lander && s1.lander) {
            const l0 = s0.lander, l1 = s1.lander;
            ['position', 'velocity', 'acceleration', 'attitude', 'angular_velocity'].forEach(key => {
                if (l0[key] && l1[key]) {
                    out.lander[key] = [
                        l0[key][0] + (l1[key][0] - l0[key][0]) * f,
                        l0[key][1] + (l1[key][1] - l0[key][1]) * f,
                        l0[key][2] + (l1[key][2] - l0[key][2]) * f
                    ];
                }
            });
            out.lander.altitude = l0.altitude + (l1.altitude - l0.altitude) * f;
            out.lander.thrust = l0.thrust + (l1.thrust - l0.thrust) * f;
            out.lander.fuel = l0.fuel + (l1.fuel - l0.fuel) * f;
            out.lander.impact_force = l0.impact_force + (l1.impact_force - l0.impact_force) * f;
        }

        out.stats = out.stats || {};
        if (s0.stats && s1.stats) {
            for (const k in s1.stats) {
                if (typeof s1.stats[k] === 'number') {
                    out.stats[k] = s0.stats[k] + (s1.stats[k] - s0.stats[k]) * f;
                }
            }
        }

        if (f >= 0.5) {
            out.soil_particles = s1.soil_particles;
            out.dust_particles = s1.dust_particles;
            out.lander = out.lander || s1.lander;
            out.lander.landed = s1.lander?.landed ?? out.lander?.landed;
        } else {
            out.soil_particles = s0.soil_particles;
            out.dust_particles = s0.dust_particles;
            out.lander = out.lander || s0.lander;
            out.lander.landed = s0.lander?.landed ?? out.lander?.landed;
        }

        return out;
    }

    _deadReckonPredict(state, dt) {
        const out = JSON.parse(JSON.stringify(state));
        out.time = state.time + dt;

        if (!state.lander) return out;
        const l = state.lander;

        const pos = l.position || [0, 0, 0];
        const vel = l.velocity || [0, 0, 0];
        const acc = l.acceleration || [0, 0, 0];
        const jerk = l.jerk || [0, 0, 0];

        const dt2 = dt * dt;
        const dt3 = dt2 * dt;

        out.lander.position = [
            pos[0] + vel[0] * dt + 0.5 * acc[0] * dt2 + (jerk[0] * dt3) / 6,
            pos[1] + vel[1] * dt + 0.5 * acc[1] * dt2 + (jerk[1] * dt3) / 6,
            pos[2] + vel[2] * dt + 0.5 * acc[2] * dt2 + (jerk[2] * dt3) / 6
        ];

        out.lander.velocity = [
            vel[0] + acc[0] * dt + 0.5 * jerk[0] * dt2,
            vel[1] + acc[1] * dt + 0.5 * jerk[1] * dt2,
            vel[2] + acc[2] * dt + 0.5 * jerk[2] * dt2
        ];

        out.lander.altitude = Math.max(0, l.altitude + (vel[1] * dt + 0.5 * acc[1] * dt2));

        if (l.attitude && l.angular_velocity) {
            out.lander.attitude = [
                l.attitude[0] + l.angular_velocity[0] * dt,
                l.attitude[1] + l.angular_velocity[1] * dt,
                l.attitude[2] + l.angular_velocity[2] * dt
            ];
        }

        return out;
    }

    _applyRenderState(state) {
        if (!state) return;

        if (state.lander && this.landerMesh) {
            const lp = state.lander.position;
            const targetPos = new THREE.Vector3(lp[0], lp[1], lp[2]);
            this.displayedLanderPos.lerp(targetPos, 0.6);
            this.landerMesh.position.copy(this.displayedLanderPos);

            const att = state.lander.attitude || [0, 0, 0];
            const targetRot = new THREE.Euler(att[0] * 0.3, att[1] * 0.5, att[2] * 0.3);
            this.displayedLanderRot.x += (targetRot.x - this.displayedLanderRot.x) * 0.6;
            this.displayedLanderRot.y += (targetRot.y - this.displayedLanderRot.y) * 0.6;
            this.displayedLanderRot.z += (targetRot.z - this.displayedLanderRot.z) * 0.6;
            this.landerMesh.rotation.copy(this.displayedLanderRot);

            if (this.thrustFlame) {
                this.thrustFlame.visible = state.lander.thrust > 100;
                if (this.thrustFlame.visible) {
                    const intensity = Math.min(1, state.lander.thrust / 10000);
                    this.thrustFlame.scale.setScalar(0.6 + intensity * 0.8);
                }
            }
        }

        if (state.soil_particles && this.soilPoints) {
            this._updateSoilParticles(state.soil_particles);
        }

        if (state.dust_particles && this.dustPoints) {
            this._updateDustParticles(state.dust_particles, state.time);
        }
    }

    _updateSoilParticles(data) {
        const positions = this.soilPoints.geometry.attributes.position.array;
        const colors = this.soilPoints.geometry.attributes.color.array;
        const sizes = this.soilPoints.geometry.attributes.size.array;
        
        const maxPoints = positions.length / 3;
        const simPositions = data.positions;
        const simColors = data.colors;
        const simSizes = data.sizes;
        const count = Math.min(simPositions.length, maxPoints);

        for (let i = 0; i < count; i++) {
            positions[i * 3] = simPositions[i][0];
            positions[i * 3 + 1] = simPositions[i][1];
            positions[i * 3 + 2] = simPositions[i][2];

            if (simColors && simColors[i]) {
                colors[i * 3] = simColors[i][0];
                colors[i * 3 + 1] = simColors[i][1];
                colors[i * 3 + 2] = simColors[i][2];
            }

            sizes[i] = (simSizes && simSizes[i]) ? simSizes[i] * 1.2 : 0.07;
        }

        for (let i = count; i < maxPoints; i++) {
            positions[i * 3 + 1] = -1000;
        }

        this.soilPoints.geometry.attributes.position.needsUpdate = true;
        this.soilPoints.geometry.attributes.color.needsUpdate = true;
        this.soilPoints.geometry.attributes.size.needsUpdate = true;
    }

    _updateDustParticles(data, simTime) {
        const positions = this.dustPoints.geometry.attributes.position.array;
        const alphas = this.dustPoints.geometry.attributes.alpha.array;
        const sizes = this.dustPoints.geometry.attributes.size.array;
        
        const maxCount = this.dustPoints.userData.maxCount;
        const simPos = data.positions;
        const simSizes = data.sizes;
        const lifetimes = data.lifetimes;
        const birthTimes = data.birth_times;
        const count = Math.min(simPos.length, maxCount);

        for (let i = 0; i < count; i++) {
            positions[i * 3] = simPos[i][0];
            positions[i * 3 + 1] = simPos[i][1];
            positions[i * 3 + 2] = simPos[i][2];

            const age = simTime - (birthTimes?.[i] || 0);
            const life = lifetimes?.[i] || 15;
            const lifeT = Math.min(1, age / life);
            const fadeIn = Math.min(1, age / 1.0);
            const fadeOut = 1 - lifeT;
            alphas[i] = fadeIn * fadeOut * 0.75;

            const baseSize = (simSizes?.[i] || 0.02) * 1.5;
            sizes[i] = baseSize * (1 + lifeT * 2.5);
        }

        for (let i = count; i < maxCount; i++) {
            positions[i * 3 + 1] = -10000;
            alphas[i] = 0;
        }

        this.dustPoints.geometry.attributes.position.needsUpdate = true;
        this.dustPoints.geometry.attributes.alpha.needsUpdate = true;
        this.dustPoints.geometry.attributes.size.needsUpdate = true;
    }

    setSplitMode(enabled) {
        if (enabled) {
            this.renderer.setSize(window.innerWidth / 2, window.innerHeight);
            this.canvas.style.width = '50%';
        } else {
            this.renderer.setSize(window.innerWidth, window.innerHeight);
            this.canvas.style.width = '100%';
        }
    }

    _bindResize() {
        window.addEventListener('resize', () => {
            const w = this.canvas.parentElement?.classList?.contains('split-view')
                ? window.innerWidth / 2
                : window.innerWidth;
            this.camera.aspect = w / window.innerHeight;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(w, window.innerHeight);
        });
    }

    start() {
        const animate = () => {
            this.frameId = requestAnimationFrame(animate);
            const delta = this.clock.getDelta();
            const elapsed = this.clock.getElapsedTime();

            this.controls.update();

            if (this.stars) {
                this.stars.rotation.y = elapsed * 0.003;
            }

            if (this.earth) {
                this.earth.rotation.y = elapsed * 0.015;
            }

            if (this.thrustFlame && this.thrustFlame.visible) {
                this.thrustFlame.children.forEach((child, idx) => {
                    if (child.userData.t !== undefined) {
                        const wobble = Math.sin(elapsed * 25 + idx * 0.7) * 0.08;
                        const baseR = child.userData.baseR;
                        child.scale.set(1 + wobble, 1, 1 + wobble * 0.5);
                    }
                });
            }

            this.landingSiteMarkers.forEach(m => {
                if (m.userData.label) {
                    m.userData.label.lookAt(this.camera.position);
                }
            });

            if (this.stateBuffer.length >= 2 && this.latestServerSimTime > 0) {
                this.renderSimTime += delta;

                const maxAhead = this.latestServerSimTime + 0.3;
                if (this.renderSimTime > maxAhead) {
                    this.renderSimTime = maxAhead;
                }

                let i0 = 0, i1 = this.stateBuffer.length - 1;
                for (let i = 0; i < this.stateBuffer.length - 1; i++) {
                    if (this.stateBuffer[i].t <= this.renderSimTime &&
                        this.stateBuffer[i + 1].t >= this.renderSimTime) {
                        i0 = i;
                        i1 = i + 1;
                        break;
                    }
                }

                const s0 = this.stateBuffer[i0];
                const s1 = this.stateBuffer[i1];
                let predictedState;

                if (i0 !== i1 && (s1.t - s0.t) > 1e-6) {
                    const f = (this.renderSimTime - s0.t) / (s1.t - s0.t);
                    const clampedF = Math.max(0, Math.min(1, f));
                    predictedState = this._interpolateState(s0.state, s1.state, clampedF);
                    this.predictionHorizon = 0;
                } else if (this.renderSimTime > s1.t) {
                    const horizon = this.renderSimTime - s1.t;
                    predictedState = this._deadReckonPredict(s1.state, horizon);
                    this.predictionHorizon = horizon;
                } else {
                    predictedState = s0.state;
                    this.predictionHorizon = 0;
                }

                this._applyRenderState(predictedState);
                this.lastRenderSimTime = this.renderSimTime;
            }

            this.renderer.render(this.scene, this.camera);
        };
        animate();
    }

    stop() {
        if (this.frameId) cancelAnimationFrame(this.frameId);
    }

    focusLander() {
        if (!this.landerMesh) return;
        const target = this.landerMesh.position.clone();
        target.y += 2;
        this.controls.target.copy(target);
        const offset = new THREE.Vector3(15, 10, 18);
        this.camera.position.copy(target.clone().add(offset));
        this.controls.update();
    }

    flyToSite(x, z) {
        const y = this._getTerrainHeightAt(x, z);
        const target = new THREE.Vector3(x, y + 3, z);
        const startTarget = this.controls.target.clone();
        const startCam = this.camera.position.clone();
        const endCam = target.clone().add(new THREE.Vector3(18, 12, 22));
        
        const duration = 800;
        const startTime = performance.now();
        
        const animateFly = () => {
            const t = Math.min(1, (performance.now() - startTime) / duration);
            const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
            
            this.controls.target.lerpVectors(startTarget, target, ease);
            this.camera.position.lerpVectors(startCam, endCam, ease);
            this.controls.update();
            
            if (t < 1) requestAnimationFrame(animateFly);
        };
        animateFly();
    }

    buildRiskHeatmap(riskData) {
        if (this.riskHeatmapMesh) {
            this.scene.remove(this.riskHeatmapMesh);
            this.riskHeatmapMesh.geometry?.dispose?.();
            this.riskHeatmapMesh.material?.dispose?.();
        }
        if (!riskData?.grid?.length) return;

        const { grid = [], worldSize = 100, resolution = 32 } = riskData;
        const side = Math.floor(Math.sqrt(grid.length));
        if (side * side !== grid.length) return;

        const canvas = document.createElement('canvas');
        canvas.width = side;
        canvas.height = side;
        const ctx = canvas.getContext('2d');
        const imgData = ctx.createImageData(side, side);

        for (let i = 0; i < grid.length; i++) {
            const r = Math.min(1.0, grid[i]);
            let R, G, B;
            if (r < 0.3) { R = 0; G = r / 0.3; B = 0.7 - r; }
            else if (r < 0.6) { const t = (r - 0.3) / 0.3; R = t; G = 0.8 - t * 0.6; B = 0; }
            else { R = 1.0; G = Math.max(0, 1.0 - (r - 0.6) * 2); B = 0; }
            const alpha = 0.18 + r * 0.35;
            imgData.data[i * 4] = Math.floor(R * 255);
            imgData.data[i * 4 + 1] = Math.floor(G * 255);
            imgData.data[i * 4 + 2] = Math.floor(B * 255);
            imgData.data[i * 4 + 3] = Math.floor(alpha * 255);
        }
        ctx.putImageData(imgData, 0, 0);

        const tex = new THREE.CanvasTexture(canvas);
        tex.needsUpdate = true;
        const geo = new THREE.PlaneGeometry(worldSize, worldSize, 1, 1);
        geo.rotateX(-Math.PI / 2);
        const mat = new THREE.MeshBasicMaterial({
            map: tex, transparent: true, opacity: 0.85,
            depthWrite: false, side: THREE.DoubleSide
        });
        this.riskHeatmapMesh = new THREE.Mesh(geo, mat);
        this.riskHeatmapMesh.position.y = 0.08;
        this.scene.add(this.riskHeatmapMesh);

        this._addRiskMarkers(riskData);
    }

    _addRiskMarkers(riskData) {
        this._clearRiskMarkers();
        const addMesh = (x, z, radius, color, opacity = 0.55) => {
            const ring = new THREE.Mesh(
                new THREE.RingGeometry(radius * 0.92, radius, 48),
                new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false })
            );
            ring.rotation.x = -Math.PI / 2;
            ring.position.set(x, 0.12, z);
            this.riskMarkerGroup.add(ring);

            const disk = new THREE.Mesh(
                new THREE.CircleGeometry(radius * 0.9, 32),
                new THREE.MeshBasicMaterial({ color, transparent: true, opacity: opacity * 0.25, side: THREE.DoubleSide, depthWrite: false })
            );
            disk.rotation.x = -Math.PI / 2;
            disk.position.set(x, 0.1, z);
            this.riskMarkerGroup.add(disk);
        };

        if (!this.riskMarkerGroup) {
            this.riskMarkerGroup = new THREE.Group();
            this.scene.add(this.riskMarkerGroup);
        }
        this._clearRiskMarkers(true);

        (riskData.craters || []).forEach(c => {
            const rad = c.radius || 3;
            addMesh(c.x, c.z, rad, 0xff4444, 0.5);
        });
        (riskData.rocks || []).forEach(r => {
            const rad = (r.radius || 1) * 2.2;
            addMesh(r.x, r.z, rad, 0xffaa44, 0.55);
        });
        (riskData.dynamic_zones || []).forEach(d => {
            addMesh(d.x, d.z, d.radius || 4, d.type === 'wake_turbulence' ? 0x8844ff : 0x66ffff, 0.4);
        });
    }

    _clearRiskMarkers(keepGroup = false) {
        if (!this.riskMarkerGroup) return;
        while (this.riskMarkerGroup.children.length > 0) {
            const child = this.riskMarkerGroup.children[0];
            this.riskMarkerGroup.remove(child);
            child.geometry?.dispose?.();
            child.material?.dispose?.();
        }
        if (!keepGroup) {
            this.scene.remove(this.riskMarkerGroup);
            this.riskMarkerGroup = null;
        }
    }

    buildTaskPath(waypoints, color = 0x00ffaa) {
        if (!waypoints || waypoints.length < 2) return;
        this.clearTaskPath();
        const pts = waypoints.map(w => {
            const y = this._getTerrainHeightAt(w.x, w.z) || 0;
            return new THREE.Vector3(w.x, y + 0.6, w.z);
        });
        const geo = new THREE.BufferGeometry().setFromPoints(pts);
        const mat = new THREE.LineDashedMaterial({
            color, dashSize: 0.8, gapSize: 0.4,
            linewidth: 2, transparent: true, opacity: 0.9
        });
        this.taskPathLine = new THREE.Line(geo, mat);
        this.taskPathLine.computeLineDistances();
        this.scene.add(this.taskPathLine);

        const startWp = waypoints[0], endWp = waypoints[waypoints.length - 1];
        const markerGeo = new THREE.SphereGeometry(0.5, 16, 16);
        this.taskPathStart = new THREE.Mesh(markerGeo, new THREE.MeshBasicMaterial({ color: 0x00ff66 }));
        this.taskPathStart.position.set(startWp.x, (this._getTerrainHeightAt(startWp.x, startWp.z) || 0) + 0.8, startWp.z);
        this.scene.add(this.taskPathStart);
        this.taskPathEnd = new THREE.Mesh(markerGeo, new THREE.MeshBasicMaterial({ color: 0xff6600 }));
        this.taskPathEnd.position.set(endWp.x, (this._getTerrainHeightAt(endWp.x, endWp.z) || 0) + 0.8, endWp.z);
        this.scene.add(this.taskPathEnd);
    }

    clearTaskPath() {
        [this.taskPathLine, this.taskPathStart, this.taskPathEnd].forEach(m => {
            if (m) {
                this.scene.remove(m);
                m.geometry?.dispose?.();
                m.material?.dispose?.();
            }
        });
        this.taskPathLine = this.taskPathStart = this.taskPathEnd = null;
    }

    updateFailsafeVisuals(failsafe) {
        if (!failsafe) return;
        if (!this.failsafeIndicator) {
            const geo = new THREE.RingGeometry(3.2, 3.6, 48);
            const mat = new THREE.MeshBasicMaterial({
                color: 0x00ff88, transparent: true, opacity: 0.7, side: THREE.DoubleSide, depthWrite: false
            });
            this.failsafeIndicator = new THREE.Mesh(geo, mat);
            this.failsafeIndicator.rotation.x = -Math.PI / 2;
            this.scene.add(this.failsafeIndicator);
        }
        if (!this.failsafeStatusText) {
            const cvs = document.createElement('canvas');
            cvs.width = 256;
            cvs.height = 64;
            const c = cvs.getContext('2d');
            c.fillStyle = 'rgba(10,20,40,0.8)';
            c.fillRect(0, 0, 256, 64);
            c.fillStyle = '#aaffcc';
            c.font = 'bold 22px sans-serif';
            c.textAlign = 'center';
            c.fillText('NORMAL', 128, 40);
            const tex = new THREE.CanvasTexture(cvs);
            this.failsafeStatusSprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
            this.failsafeStatusSprite.scale.set(6, 1.5, 1);
            this.scene.add(this.failsafeStatusSprite);
        }
        const mode = failsafe.current_mode || 'NORMAL';
        let color = 0x00ff88;
        let txtColor = '#aaffcc';
        switch (mode) {
            case 'ATTITUDE_RECOVERY': color = 0xffaa00; txtColor = '#ffdd88'; break;
            case 'ABORT_AND_HOVER': color = 0x44aaff; txtColor = '#88ccff'; break;
            case 'GO_AROUND': color = 0xff6644; txtColor = '#ffaa88'; break;
            case 'DIVERSION_LANDING': color = 0xff44aa; txtColor = '#ffaacc'; break;
            case 'EMERGENCY_TOUCHDOWN': color = 0xff2222; txtColor = '#ff8888'; break;
        }
        this.failsafeIndicator.material.color.setHex(color);
        const lp = this.displayedLanderPos || this.landerMesh?.position;
        if (lp) {
            this.failsafeIndicator.position.set(lp.x, 0.35, lp.z);
            this.failsafeStatusSprite.position.set(lp.x, lp.y + 5.5, lp.z);
            const cvs = this.failsafeStatusSprite.material.map.image;
            const c = cvs.getContext('2d');
            c.clearRect(0, 0, 256, 64);
            c.fillStyle = 'rgba(10,20,40,0.85';
            c.fillRect(0, 0, 256, 64);
            c.fillStyle = txtColor;
            c.font = 'bold 20px sans-serif';
            c.textAlign = 'center';
            c.fillText(mode.replace(/_/g, ' '), 128, 38);
            this.failsafeStatusSprite.material.map.needsUpdate = true;
        }
    }
}

export default LunarScene;
