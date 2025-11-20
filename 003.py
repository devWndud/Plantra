
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from flask import Flask, render_template, Response, request, jsonify, send_from_directory
import os
import sqlite3
from datetime import datetime
from threading import Lock, Thread
import time
import asyncio
import json
import websockets



WS_HOST = "0.0.0.0"
WS_PORT = 9000

app = Flask(__name__)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_DIR = os.path.join(BASE_DIR, "target")
os.makedirs(TARGET_DIR, exist_ok=True)


try:
	model = load_model('model.h5')
	print("✅ Model loaded successfully")
except Exception as e:
	print(f"❌ Failed to load model: {e}")
	raise


DB_PATH = os.path.join(BASE_DIR, "predictions.db")
_db_lock = Lock()

def init_db():
	with _db_lock:
		conn = sqlite3.connect(DB_PATH)
		cur = conn.cursor()
		cur.execute(
			"""
			CREATE TABLE IF NOT EXISTS predictions (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				timestamp TEXT NOT NULL,
				label TEXT NOT NULL,
				p0 REAL NOT NULL,
				p1 REAL NOT NULL,
				p2 REAL NOT NULL,
				filename TEXT NOT NULL,
				grid_position TEXT
			)
			"""
		)
		
		try:
			cur.execute("ALTER TABLE predictions ADD COLUMN grid_position TEXT")
		except sqlite3.OperationalError:
			pass  
		conn.commit()
		conn.close()

init_db()


labels = {0: 'Healthy', 1: 'Powdery', 2: 'Rust'}


camera_lock = Lock()
latest_frame = None
camera_running = True
last_prediction = None


sensor_data = {
	"temperature": None,
	"humidity": None,
	"light": None,
	"soil_moisture": None,
	"timestamp": None
}
sensor_lock = Lock()


web_clients = set()
web_clients_lock = Lock()  

def camera_loop(image_path: str = None):
	global latest_frame
	
	if image_path:
		img = cv2.imread(image_path)
		if img is None:
			print(f"❌ Failed to load image: {image_path}")
			return
		print(f"✅ Loaded image: {image_path}")
		
		while camera_running:
			with camera_lock:
				latest_frame = img.copy()
			time.sleep(0.033)  
	else:
		
		cam = cv2.VideoCapture(0)
		try:
			while camera_running:
				ret, frame = cam.read()
				if not ret:
					time.sleep(0.05)
					continue
				with camera_lock:
					latest_frame = frame.copy()
		finally:
			cam.release()




GRID_ROWS = 3
GRID_COLS = 5
grid_images = {}




for row in range(GRID_ROWS):
	grid_images[row] = {}
	for col in range(GRID_COLS):
		if row == 0:  
			healthy_files = [
				"9fe174c9e157850a.jpg", "9fd8a0ed6cc0b352.jpg", "9fd72a18e1691527.jpg",
				"9fd400d5d66976a2.jpg", "9fd08acafc84e664.jpg"
			]
			grid_images[row][col] = os.path.join(BASE_DIR, "Dataset", "Train", "Train", "Healthy", healthy_files[col])
		elif row == 1:  
			powdery_files = [
				"fff11a16638e2514.jpg", "fff094a1d85289a5.jpg", "ff38378920ba812f.jpg",
				"fe95c360952ec12d.jpg", "fe860dff043e3818.jpg"
			]
			grid_images[row][col] = os.path.join(BASE_DIR, "Dataset", "Train", "Train", "Powdery", powdery_files[col])
		else:  
			rust_files = [
				"ffcbc7d2e030e050.jpg", "ffb7de908858884a.jpg", "fc3c93c923967303.jpg",
				"fbe5c19185a5d115.jpg", "fae0951a49a587d6.jpg"
			]
			grid_images[row][col] = os.path.join(BASE_DIR, "Dataset", "Train", "Train", "Rust", rust_files[col])




IMAGE_PATH = None
camera_thread = Thread(target=camera_loop, args=(IMAGE_PATH,), daemon=True)
camera_thread.start()

def preprocess_for_model(frame_bgr):
	img = cv2.resize(frame_bgr, (225, 225))
	x = img_to_array(img).astype('float32') / 255.0
	x = np.expand_dims(x, axis=0)
	return x

def predict_from_frame(frame_bgr):
	x = preprocess_for_model(frame_bgr)
	preds = model.predict(x, verbose=0)[0]
	label_idx = int(np.argmax(preds))
	return {
		"label": labels[label_idx],
		"probs": preds.tolist()
	}

def save_prediction(frame_bgr, prediction, grid_position=None):
	timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
	filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
	filepath = os.path.join(TARGET_DIR, filename)
	try:
		cv2.imwrite(filepath, frame_bgr)
	except Exception as e:
		print(f"Warning: Failed to save image: {e}")
		return None, timestamp
	p0, p1, p2 = prediction["probs"]
	with _db_lock:
		conn = sqlite3.connect(DB_PATH)
		try:
			cur = conn.cursor()
			cur.execute(
				"INSERT INTO predictions (timestamp, label, p0, p1, p2, filename, grid_position) VALUES (?, ?, ?, ?, ?, ?, ?)",
				(timestamp, prediction["label"], float(p0), float(p1), float(p2), filename, grid_position)
			)
			conn.commit()
		except Exception as e:
			print(f"Error saving prediction to DB: {e}")
			conn.rollback()
		finally:
			conn.close()
	return filename, timestamp

def draw_overlay(frame_bgr, text):
	overlay = frame_bgr.copy()
	cv2.rectangle(overlay, (0, 0), (frame_bgr.shape[1], 60), (20, 20, 24), -1)
	alpha = 0.5
	cv2.addWeighted(overlay, alpha, frame_bgr, 1 - alpha, 0, frame_bgr)
	cv2.putText(frame_bgr, text, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
	return frame_bgr

def gen_frames():
	last_label_text = "Waiting for prediction..."
	while True:
		with camera_lock:
			frame = None if latest_frame is None else latest_frame.copy()
		if frame is None:
			blank = np.zeros((480, 640, 3), dtype=np.uint8)
			img = draw_overlay(blank, "No camera frame yet...")
		else:
			img = draw_overlay(frame, last_label_text)
		ret, buffer = cv2.imencode('.jpg', img)
		if not ret:
			continue
		frame_bytes = buffer.tobytes()
		yield (b'--frame\r\n'
			   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
	return render_template('index.html')

@app.route('/video_feed')
def video_feed():
	return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict():
	with camera_lock:
		frame = None if latest_frame is None else latest_frame.copy()
	if frame is None:
		return jsonify({"ok": False, "error": "Camera not ready"}), 503
	result = predict_from_frame(frame)
	filename, timestamp = save_prediction(frame, result)
	payload = {
		"ok": True,
		"label": result["label"],
		"probs": {
			"Healthy": result["probs"][0],
			"Powdery": result["probs"][1],
			"Rust": result["probs"][2],
		},
		"filename": filename,
		"timestamp": timestamp
	}
	global last_prediction
	last_prediction = payload
	return jsonify(payload)

@app.route('/last_prediction')
def last_prediction_route():
	if last_prediction is None:
		return jsonify({"ok": False, "error": "No prediction yet"}), 404
	return jsonify({"ok": True, **last_prediction})

@app.route('/api/sensor_data')
def get_sensor_data():
	with sensor_lock:
		return jsonify({
			"ok": True,
			"temperature": sensor_data["temperature"],
			"humidity": sensor_data["humidity"],
			"light": sensor_data["light"],
			"soil_moisture": sensor_data["soil_moisture"],
			"timestamp": sensor_data["timestamp"]
		})

@app.route('/api/sensor_data', methods=['POST'])
def update_sensor_data():
	global sensor_data
	data = request.get_json()
	if not data:
		return jsonify({"ok": False, "error": "No data provided"}), 400
	
	with sensor_lock:
		if "temperature" in data:
			sensor_data["temperature"] = float(data["temperature"]) if data["temperature"] is not None else None
		if "humidity" in data:
			sensor_data["humidity"] = float(data["humidity"]) if data["humidity"] is not None else None
		if "light" in data:
			sensor_data["light"] = float(data["light"]) if data["light"] is not None else None
		if "soil_moisture" in data:
			sensor_data["soil_moisture"] = float(data["soil_moisture"]) if data["soil_moisture"] is not None else None
		sensor_data["timestamp"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
	
	return jsonify({"ok": True, "message": "Sensor data updated"})

@app.route('/history')
def history():
	records = []
	with _db_lock:
		conn = sqlite3.connect(DB_PATH)
		try:
			cur = conn.cursor()
			cur.execute("SELECT id, timestamp, label, p0, p1, p2, filename, grid_position FROM predictions ORDER BY id DESC")
			rows = cur.fetchall()
			records = [
				{
					"id": r[0],
					"timestamp": r[1],
					"label": r[2],
					"p0": r[3],
					"p1": r[4],
					"p2": r[5],
					"filename": r[6],
					"grid_position": r[7] if len(r) > 7 else None,
				} for r in rows
			]
		except Exception as e:
			print(f"Error loading history: {e}")
		finally:
			conn.close()
	return render_template('history.html', records=records)

@app.route('/map')
def map_view():
	return render_template('map.html')

@app.route('/analytics')
def analytics():
	return render_template('analytics.html')

@app.route('/api/statistics')
def get_statistics():
	stats = {
		"disease_distribution": {},
		"time_series": [],
		"grid_distribution": {},
		"total_predictions": 0,
		"recent_stats": {}
	}
	
	with _db_lock:
		conn = sqlite3.connect(DB_PATH)
		try:
			cur = conn.cursor()
			
			
			cur.execute("SELECT label, COUNT(*) as count FROM predictions GROUP BY label")
			rows = cur.fetchall()
			for row in rows:
				stats["disease_distribution"][row[0]] = row[1]
			
			
			cur.execute("""
				SELECT substr(timestamp, 1, 10) as date, label, COUNT(*) as count 
				FROM predictions 
				WHERE timestamp >= datetime('now', '-7 days')
				GROUP BY substr(timestamp, 1, 10), label
				ORDER BY date
			""")
			time_rows = cur.fetchall()
			date_dict = {}
			for row in time_rows:
				date = row[0]
				if date not in date_dict:
					date_dict[date] = {"date": date, "Healthy": 0, "Powdery": 0, "Rust": 0}
				date_dict[date][row[1]] = row[2]
			stats["time_series"] = list(date_dict.values())
			
			
			cur.execute("""
				SELECT grid_position, label, COUNT(*) as count 
				FROM predictions 
				WHERE grid_position IS NOT NULL
				GROUP BY grid_position, label
			""")
			grid_rows = cur.fetchall()
			for row in grid_rows:
				pos = row[0]
				if pos not in stats["grid_distribution"]:
					stats["grid_distribution"][pos] = {"Healthy": 0, "Powdery": 0, "Rust": 0}
				stats["grid_distribution"][pos][row[1]] = row[2]
			
			
			cur.execute("SELECT COUNT(*) FROM predictions")
			stats["total_predictions"] = cur.fetchone()[0]
			
			
			cur.execute("""
				SELECT label, COUNT(*) as count 
				FROM predictions 
				WHERE timestamp >= datetime('now', '-1 day')
				GROUP BY label
			""")
			recent_rows = cur.fetchall()
			for row in recent_rows:
				stats["recent_stats"][row[0]] = row[1]
			
		except Exception as e:
			print(f"Error loading statistics: {e}")
		finally:
			conn.close()
	
	return jsonify(stats)

@app.route('/predict_grid/<int:row>/<int:col>', methods=['POST'])
def predict_grid(row, col):
	if row < 0 or row >= GRID_ROWS or col < 0 or col >= GRID_COLS:
		return jsonify({"ok": False, "error": "Invalid grid position"}), 400
	img_path = grid_images.get(row, {}).get(col)
	if not img_path or not os.path.exists(img_path):
		return jsonify({"ok": False, "error": f"No image set for position ({row}, {col})"}), 404
	img = cv2.imread(img_path)
	if img is None:
		return jsonify({"ok": False, "error": "Failed to load image"}), 500
	result = predict_from_frame(img)
	grid_pos = f"{row},{col}"
	filename, timestamp = save_prediction(img, result, grid_position=grid_pos)
	payload = {
		"ok": True,
		"label": result["label"],
		"probs": {
			"Healthy": result["probs"][0],
			"Powdery": result["probs"][1],
			"Rust": result["probs"][2],
		},
		"filename": filename,
		"timestamp": timestamp,
		"grid_position": grid_pos
	}
	global last_prediction
	last_prediction = payload
	return jsonify(payload)

@app.route('/set_grid_image/<int:row>/<int:col>', methods=['POST'])
def set_grid_image(row, col):
	if row < 0 or row >= GRID_ROWS or col < 0 or col >= GRID_COLS:
		return jsonify({"ok": False, "error": "Invalid grid position"}), 400
	data = request.get_json()
	img_path = data.get('image_path')
	if not img_path or not os.path.exists(img_path):
		return jsonify({"ok": False, "error": "Image path not found"}), 404
	grid_images[row][col] = img_path
	return jsonify({"ok": True, "message": f"Image set for position ({row}, {col})"})

@app.route('/get_grid_status')
def get_grid_status():
	
	status = {}
	with _db_lock:
		conn = sqlite3.connect(DB_PATH)
		try:
			cur = conn.cursor()
			for row in range(GRID_ROWS):
				for col in range(GRID_COLS):
					grid_pos = f"{row},{col}"
					cur.execute(
						"SELECT id, timestamp, label, p0, p1, p2, filename FROM predictions WHERE grid_position = ? ORDER BY id DESC LIMIT 1",
						(grid_pos,)
					)
					row_data = cur.fetchone()
					if row_data:
						status[f"{row},{col}"] = {
							"id": row_data[0],
							"timestamp": row_data[1],
							"label": row_data[2],
							"p0": row_data[3],
							"p1": row_data[4],
							"p2": row_data[5],
							"filename": row_data[6],
							"has_image": grid_images.get(row, {}).get(col) is not None
						}
					else:
						status[f"{row},{col}"] = {
							"has_image": grid_images.get(row, {}).get(col) is not None
						}
		except Exception as e:
			print(f"Error loading grid status: {e}")
		finally:
			conn.close()
	return jsonify(status)

@app.route('/target/<path:filename>')
def serve_saved_image(filename):
	return send_from_directory(TARGET_DIR, filename)

@app.route('/delete_prediction/<int:pred_id>', methods=['DELETE'])
def delete_prediction(pred_id):
	with _db_lock:
		conn = sqlite3.connect(DB_PATH)
		cur = conn.cursor()
		
		cur.execute("SELECT filename FROM predictions WHERE id = ?", (pred_id,))
		row = cur.fetchone()
		if not row:
			conn.close()
			return jsonify({"ok": False, "error": "Record not found"}), 404
		filename = row[0]
		
		cur.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
		conn.commit()
		conn.close()
	
	filepath = os.path.join(TARGET_DIR, filename)
	if os.path.exists(filepath):
		try:
			os.remove(filepath)
		except Exception as e:
			print(f"Warning: Failed to delete image file: {e}")
	return jsonify({"ok": True, "message": "Deleted successfully"})


async def broadcast_to_web_clients(message):
	"""웹 클라이언트들에게 메시지 브로드캐스트"""
	global web_clients
	disconnected = set()
	with web_clients_lock:
		for client in web_clients:
			try:
				await client.send(message)
			except Exception:
				disconnected.add(client)
		
		web_clients -= disconnected

async def ws_handler(websocket, path):
	
	client_type = "unknown"
	
	try:
		await websocket.send(json.dumps({"type": "hello", "message": "PLANTRA WS ready", "status": "camera_ready"}))
		
		
		is_web_client = False
		
		async for message in websocket:
			try:
				
				try:
					data = json.loads(message)
					cmd = data.get("command", "").strip().upper()
				except json.JSONDecodeError:
					
					cmd = message.strip().upper()
					data = {}
				
				
				if cmd == "SUBSCRIBE" or cmd == "WEB_CLIENT":
					with web_clients_lock:
						web_clients.add(websocket)
					is_web_client = True
					client_type = "web"
					await websocket.send(json.dumps({
						"type": "subscribed",
						"message": "Subscribed to sensor updates"
					}))
					
					with sensor_lock:
						current_sensor = sensor_data.copy()
					await websocket.send(json.dumps({
						"type": "sensor_data",
						"ok": True,
						**current_sensor
					}))
					continue
				
				
				if cmd == "CAPTURE" or cmd == "PREDICT":
					with camera_lock:
						frame = None if latest_frame is None else latest_frame.copy()
					if frame is None:
						payload = {"ok": False, "error": "Camera not ready", "type": "error"}
						await websocket.send(json.dumps(payload))
						continue
					
					
					result = predict_from_frame(frame)
					filename, timestamp = save_prediction(frame, result)
					payload = {
						"ok": True,
						"type": "prediction",
						"label": result["label"],
						"probs": {
							"Healthy": float(result["probs"][0]),
							"Powdery": float(result["probs"][1]),
							"Rust": float(result["probs"][2]),
						},
						"filename": filename,
						"timestamp": timestamp
					}
					global last_prediction
					last_prediction = payload
					await websocket.send(json.dumps(payload))
					
					await broadcast_to_web_clients(json.dumps(payload))
				
				elif cmd == "SENSOR" or "temperature" in data or "humidity" in data or "light" in data or "soil_moisture" in data:
					with sensor_lock:
						if "temperature" in data:
							sensor_data["temperature"] = float(data["temperature"]) if data["temperature"] is not None else None
						if "humidity" in data:
							sensor_data["humidity"] = float(data["humidity"]) if data["humidity"] is not None else None
						if "light" in data:
							sensor_data["light"] = float(data["light"]) if data["light"] is not None else None
						if "soil_moisture" in data:
							sensor_data["soil_moisture"] = float(data["soil_moisture"]) if data["soil_moisture"] is not None else None
						sensor_data["timestamp"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
					
					
					sensor_payload = {
						"type": "sensor_data",
						"ok": True,
						"temperature": sensor_data["temperature"],
						"humidity": sensor_data["humidity"],
						"light": sensor_data["light"],
						"soil_moisture": sensor_data["soil_moisture"],
						"timestamp": sensor_data["timestamp"]
					}
					await broadcast_to_web_clients(json.dumps(sensor_payload))
					
					
					payload = {
						"ok": True,
						"type": "sensor_update",
						"message": "Sensor data updated",
						"timestamp": sensor_data["timestamp"]
					}
					await websocket.send(json.dumps(payload))
				else:
					await websocket.send(json.dumps({"ok": False, "error": "Unknown command", "type": "error"}))
			except Exception as e:
				await websocket.send(json.dumps({"ok": False, "error": str(e), "type": "error"}))
	except websockets.exceptions.ConnectionClosed:
		pass
	finally:
		
		with web_clients_lock:
			web_clients.discard(websocket)

async def ws_main(host: str = WS_HOST, port: int = WS_PORT):
	print(f"🔌 WebSocket Server Running (ws://{host}:{port})")
	async with websockets.serve(ws_handler, host, port):
		await asyncio.Future()

def start_ws_server():
	asyncio.run(ws_main(WS_HOST, WS_PORT))

def auto_predict_all_grid():
	"""서버 시작 시 모든 격자 위치에 대해 자동으로 판별 수행"""
	time.sleep(2)  
	print("🔄 Auto-predicting all grid positions...")
	for row in range(GRID_ROWS):
		for col in range(GRID_COLS):
			img_path = grid_images.get(row, {}).get(col)
			if img_path and os.path.exists(img_path):
				try:
					img = cv2.imread(img_path)
					if img is not None:
						result = predict_from_frame(img)
						grid_pos = f"{row},{col}"
						save_prediction(img, result, grid_position=grid_pos)
						print(f"✅ Grid ({row},{col}): {result['label']}")
				except Exception as e:
					print(f"❌ Grid ({row},{col}) error: {e}")

if __name__ == '__main__':
	
	
	ws_thread = Thread(target=start_ws_server, daemon=True)
	ws_thread.start()
	
	auto_predict_thread = Thread(target=auto_predict_all_grid, daemon=True)
	auto_predict_thread.start()
	app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
