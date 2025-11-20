import asyncio
import websockets
import json
import time
import random

# 003.py 서버 주소
WS_SERVER = "ws://localhost:9000"

# 센서 데이터 시뮬레이션 (실제 센서가 있다면 여기를 수정)
def get_sensor_data():
	"""
	실제 센서에서 데이터를 읽어오는 함수
	실제 센서가 있다면 여기를 수정하세요.
	예: 
	- 온도: DHT22, DS18B20 등
	- 습도: DHT22 등
	- 조도: 광센서 등
	"""
	# 시뮬레이션 데이터 (실제 센서로 교체 가능)
	temperature = 25.0 + random.uniform(-2, 2)  # 23-27도 범위
	humidity = 60.0 + random.uniform(-5, 5)     # 55-65% 범위
	light = 500 + random.uniform(-100, 100)      # 400-600 lux 범위
	
	return {
		"temperature": round(temperature, 1),
		"humidity": round(humidity, 1),
		"light": round(light, 0)
	}

async def send_sensor_data():
	"""웹소켓으로 센서 데이터를 전송"""
	try:
		print(f"🔌 Connecting to {WS_SERVER}...")
		async with websockets.connect(WS_SERVER) as websocket:
			# 서버로부터 초기 메시지 수신
			hello = await websocket.recv()
			print(f"✅ Connected: {hello}")
			
			# 주기적으로 센서 데이터 전송
			while True:
				sensor_values = get_sensor_data()
				
				# 센서 데이터를 JSON으로 전송
				message = json.dumps({
					"command": "SENSOR",
					"temperature": sensor_values["temperature"],
					"humidity": sensor_values["humidity"],
					"light": sensor_values["light"]
				})
				
				await websocket.send(message)
				print(f"📤 Sent: {sensor_values}")
				
				# 서버 응답 확인
				try:
					response = await asyncio.wait_for(websocket.recv(), timeout=1.0)
					response_data = json.loads(response)
					if response_data.get("ok"):
						print(f"✅ Server confirmed: {response_data.get('message', 'OK')}")
					else:
						print(f"⚠️ Server error: {response_data.get('error', 'Unknown error')}")
				except asyncio.TimeoutError:
					pass  # 응답이 없어도 계속 진행
				
				# 3초마다 전송 (원하는 주기로 변경 가능)
				await asyncio.sleep(3)
				
	except websockets.exceptions.ConnectionClosed:
		print("❌ Connection closed by server")
	except Exception as e:
		print(f"❌ Error: {e}")
		print("🔄 Retrying in 5 seconds...")
		await asyncio.sleep(5)
		await send_sensor_data()  # 재연결 시도

async def main():
	"""메인 함수"""
	print("🌱 PLANTRA Sensor Client Starting...")
	print(f"📡 Target: {WS_SERVER}")
	print("Press Ctrl+C to stop\n")
	
	try:
		await send_sensor_data()
	except KeyboardInterrupt:
		print("\n👋 Shutting down...")

if __name__ == "__main__":
	asyncio.run(main())

