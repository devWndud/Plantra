import asyncio
import websockets

async def handler(websocket):
    print("✅ FTC connected")
    try:
        async for message in websocket:
            print("📩 From FTC:", message)
            await websocket.send("Hello from Python!")
    except websockets.exceptions.ConnectionClosed:
        print("❌ FTC disconnected")

async def main():
    async with websockets.serve(handler, "192.168.43.50", 9000):
        print("🔌 WebSocket server running on ws://192.168.43.50:9000")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
