package org.firstinspires.ftc.teamcode;

import com.qualcomm.robotcore.eventloop.opmode.LinearOpMode;
import com.qualcomm.robotcore.eventloop.opmode.TeleOp;

import org.java_websocket.client.WebSocketClient;
import org.java_websocket.handshake.ServerHandshake;

import java.net.URI;

@TeleOp(name="Main", group="Sensor")
public class Main extends LinearOpMode {

    private WebSocketClient client;

    @Override
    public void runOpMode() {
        try {
            URI uri = new URI("ws://192.168.43.50:9000");

            client = new WebSocketClient(uri) {
                @Override
                public void onOpen(ServerHandshake handshakedata) {
                    telemetry.addData("WebSocket", "✅ Connected to Python");
                    telemetry.update();
                }

                @Override
                public void onMessage(String message) {
                    telemetry.addData("📩 From Python", message);
                    telemetry.update();
                }

                @Override
                public void onClose(int code, String reason, boolean remote) {
                    telemetry.addData("WebSocket", "❌ Closed");
                    telemetry.update();
                }

                @Override
                public void onError(Exception ex) {
                    telemetry.addData("WebSocket Error", ex.getMessage());
                    telemetry.update();
                }
            };
            client.connect();
        } catch (Exception e) {
            telemetry.addData("Error", e.getMessage());
        }

        waitForStart();

        while (opModeIsActive()) {
            if (client != null && client.isOpen()) {
                client.send("CAPTURE");
            } else {
                telemetry.addData("WebSocket", "Not connected");
            }
            telemetry.update();
            sleep(5000);
        }
    }
}
