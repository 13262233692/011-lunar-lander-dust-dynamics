import asyncio
import json
import time
import sys
import os
from typing import Dict, Optional
from datetime import datetime

try:
    import websockets
except ImportError:
    print("正在安装 websockets 依赖...")
    os.system(f"{sys.executable} -m pip install websockets numpy scipy")
    import websockets

from sph_solver import SPHEngine


class SimulationServer:
    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port
        self.engine = SPHEngine()
        self.clients = set()
        self.running = False
        self.paused = False
        self.speed_multiplier = 1.0
        self.mission_id = None
        self.landing_sites: Dict[str, Dict] = {}
        self.active_site_id: Optional[str] = None
        self.last_broadcast = 0
        self.broadcast_interval = 0.05
        self.frame_count = 0
        self.fps = 0
        self._fps_timer = time.time()

    async def register_client(self, websocket):
        self.clients.add(websocket)
        print(f"[仿真层] 客户端已连接, 当前连接数: {len(self.clients)}")
        
        try:
            terrain_data = self.engine.get_terrain_data()
            await websocket.send(json.dumps({
                'type': 'terrain_data',
                'data': terrain_data,
                'timestamp': time.time()
            }))
            print(f"[仿真层] 已发送地形数据: 分辨率{terrain_data['resolution']}x{terrain_data['resolution']}")
            
            state = self.engine.get_state()
            await websocket.send(json.dumps({
                'type': 'simulation_state',
                'data': state,
                'timestamp': time.time(),
                'latency_ms': 0
            }))
        except Exception as e:
            print(f"[仿真层] 初始化发送失败: {e}")

    async def unregister_client(self, websocket):
        self.clients.discard(websocket)
        print(f"[仿真层] 客户端已断开, 当前连接数: {len(self.clients)}")

    async def broadcast(self, message: str):
        if not self.clients:
            return
        dead = set()
        for client in self.clients:
            try:
                await client.send(message)
            except Exception:
                dead.add(client)
        for c in dead:
            self.clients.discard(c)

    async def handle_message(self, websocket, message: str):
        try:
            data = json.loads(message)
            msg_type = data.get('type')
            payload = data.get('data', {})
            
            if msg_type == 'start_mission':
                site_id = payload.get('site_id')
                self.mission_id = payload.get('mission_id', f"mission_{int(time.time())}")
                self.active_site_id = site_id
                
                if site_id and site_id in self.landing_sites:
                    site = self.landing_sites[site_id]
                    self.engine.set_lander_position(
                        site.get('x', 0),
                        site.get('start_altitude', 100),
                        site.get('z', 0)
                    )
                
                self.engine.lander_state['landed'] = False
                self.engine.lander_state['impact_force'] = 0.0
                self.running = True
                self.paused = False
                
                print(f"[仿真层] 任务启动: {self.mission_id}, 着陆点: {site_id}")
                await self.broadcast(json.dumps({
                    'type': 'mission_started',
                    'data': {'mission_id': self.mission_id, 'site_id': site_id},
                    'timestamp': time.time()
                }))
            
            elif msg_type == 'pause_mission':
                self.paused = True
                print("[仿真层] 任务暂停")
            
            elif msg_type == 'resume_mission':
                self.paused = False
                print("[仿真层] 任务继续")
            
            elif msg_type == 'reset_mission':
                self.engine.reset()
                self.running = False
                self.paused = False
                self.mission_id = None
                self.active_site_id = None
                
                if self.active_site_id and self.active_site_id in self.landing_sites:
                    site = self.landing_sites[self.active_site_id]
                    self.engine.set_lander_position(
                        site.get('x', 0),
                        site.get('start_altitude', 100),
                        site.get('z', 0)
                    )
                
                print("[仿真层] 任务已重置")
                state = self.engine.get_state()
                await self.broadcast(json.dumps({
                    'type': 'simulation_state',
                    'data': state,
                    'timestamp': time.time(),
                    'latency_ms': 0
                }))
                await self.broadcast(json.dumps({
                    'type': 'mission_reset',
                    'timestamp': time.time()
                }))
            
            elif msg_type == 'set_speed':
                speed = float(payload.get('value', 1.0))
                self.speed_multiplier = max(0.1, min(10.0, speed))
                print(f"[仿真层] 模拟速度: {self.speed_multiplier}x")
            
            elif msg_type == 'add_landing_site':
                site = payload
                site_id = site.get('id', f"site_{int(time.time())}")
                self.landing_sites[site_id] = {
                    'id': site_id,
                    'name': site.get('name', f'着陆点 {len(self.landing_sites) + 1}'),
                    'x': float(site.get('x', 0)),
                    'z': float(site.get('z', 0)),
                    'start_altitude': float(site.get('start_altitude', 100)),
                    'priority': int(site.get('priority', 1)),
                    'created_at': datetime.now().isoformat()
                }
                print(f"[仿真层] 新增着陆点: {self.landing_sites[site_id]['name']}")
                await self.broadcast(json.dumps({
                    'type': 'landing_site_added',
                    'data': self.landing_sites[site_id],
                    'timestamp': time.time()
                }))
            
            elif msg_type == 'remove_landing_site':
                site_id = payload.get('site_id')
                if site_id in self.landing_sites:
                    del self.landing_sites[site_id]
                    print(f"[仿真层] 删除着陆点: {site_id}")
            
            elif msg_type == 'select_landing_site':
                site_id = payload.get('site_id')
                if site_id in self.landing_sites:
                    self.active_site_id = site_id
                    site = self.landing_sites[site_id]
                    if not self.running:
                        self.engine.set_lander_position(
                            site.get('x', 0),
                            site.get('start_altitude', 100),
                            site.get('z', 0)
                        )
                    print(f"[仿真层] 选择着陆点: {site_id}")
            
            elif msg_type == 'request_terrain':
                terrain_data = self.engine.get_terrain_data()
                await websocket.send(json.dumps({
                    'type': 'terrain_data',
                    'data': terrain_data,
                    'timestamp': time.time()
                }))
            
            elif msg_type == 'ping':
                await websocket.send(json.dumps({
                    'type': 'pong',
                    'timestamp': time.time(),
                    'client_timestamp': data.get('timestamp'),
                    'fps': self.fps,
                    'client_count': len(self.clients)
                }))
            
            elif msg_type == 'request_state':
                state = self.engine.get_state()
                await websocket.send(json.dumps({
                    'type': 'simulation_state',
                    'data': state,
                    'timestamp': time.time(),
                    'latency_ms': 0
                }))

        except Exception as e:
            print(f"[仿真层] 消息处理错误: {e}")
            import traceback
            traceback.print_exc()

    async def simulation_loop(self):
        print("[仿真层] 模拟循环启动...")
        
        while True:
            try:
                if self.running and not self.paused:
                    steps_per_frame = max(1, int(2 * self.speed_multiplier))
                    for _ in range(steps_per_frame):
                        self.engine.step()
                    
                    self.frame_count += 1
                    now = time.time()
                    if now - self._fps_timer >= 1.0:
                        self.fps = self.frame_count
                        self.frame_count = 0
                        self._fps_timer = now
                    
                    if now - self.last_broadcast >= self.broadcast_interval:
                        state = self.engine.get_state()
                        state['stats']['fps'] = self.fps
                        msg = json.dumps({
                            'type': 'simulation_state',
                            'data': state,
                            'timestamp': now,
                            'mission_id': self.mission_id
                        })
                        await self.broadcast(msg)
                        self.last_broadcast = now
                        
                        if state['lander']['landed'] and self.running:
                            self.running = False
                            impact_kn = state['lander']['impact_force'] / 1000.0
                            print(f"[仿真层] 着陆完成! 冲击载荷: {impact_kn:.2f} kN, "
                                  f"土壤粒子: {state['stats']['soil_count']}, "
                                  f"尘埃粒子: {state['stats']['dust_count']}")
                            await self.broadcast(json.dumps({
                                'type': 'mission_completed',
                                'data': {
                                    'mission_id': self.mission_id,
                                    'site_id': self.active_site_id,
                                    'impact_force': state['lander']['impact_force'],
                                    'dust_count': state['stats']['dust_count'],
                                    'soil_count': state['stats']['soil_count'],
                                    'landing_time': state['time']
                                },
                                'timestamp': time.time()
                            }))
                else:
                    now = time.time()
                    if now - self.last_broadcast >= 0.2:
                        state = self.engine.get_state()
                        state['stats']['fps'] = self.fps
                        msg = json.dumps({
                            'type': 'simulation_state',
                            'data': state,
                            'timestamp': now,
                            'mission_id': self.mission_id
                        })
                        await self.broadcast(msg)
                        self.last_broadcast = now
                
                await asyncio.sleep(0.001)
                
            except Exception as e:
                print(f"[仿真层] 模拟循环错误: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(0.1)

    async def handle_client(self, websocket):
        await self.register_client(websocket)
        try:
            async for message in websocket:
                await self.handle_message(websocket, message)
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception as e:
            print(f"[仿真层] 客户端错误: {e}")
        finally:
            await self.unregister_client(websocket)

    async def start(self):
        print(f"[仿真层] SPH月壤动力学模拟服务启动")
        print(f"[仿真层] WebSocket: ws://{self.host}:{self.port}")
        print(f"[仿真层] 重力加速度: {self.engine.params.GRAVITY} m/s²")
        print(f"[仿真层] 土壤密度: {self.engine.params.SOIL_DENSITY} kg/m³")
        print(f"[仿真层] 初始土壤粒子: {len(self.engine.particles['positions'])}")
        print(f"[仿真层] 地形分辨率: {self.engine.terrain_resolution}x{self.engine.terrain_resolution}")
        print(f"[仿真层] 等待中台服务连接...")
        
        server = await websockets.serve(self.handle_client, self.host, self.port)
        sim_task = asyncio.create_task(self.simulation_loop())
        
        await server.wait_closed()
        sim_task.cancel()


def main():
    host = os.environ.get('SIM_HOST', 'localhost')
    port = int(os.environ.get('SIM_PORT', '8765'))
    
    server = SimulationServer(host=host, port=port)
    
    try:
        asyncio.run(server.start())
    except KeyboardInterrupt:
        print("\n[仿真层] 服务停止")
    except Exception as e:
        print(f"[仿真层] 启动失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
