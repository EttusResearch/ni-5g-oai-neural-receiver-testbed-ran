import grpc
import json
import time
from concurrent import futures
import threading
from lib import data_recording_config_grpc_pb2
from lib import data_recording_config_grpc_pb2_grpc

# Shared variable to store the received configuration
received_config = None
config_lock = threading.Lock()
status = "Not_Received"
server = None
server_status = None

# Server implementation
class ConfigServiceServicer(data_recording_config_grpc_pb2_grpc.ConfigServiceServicer):
    def __init__(self):
        self.status = {}

    def SendConfig(self, request, context):
        global received_config, status
        config_data = request.config_data
        try:
            config_json = json.loads(config_data)
            with config_lock:
                received_config = config_json
                status = "Received"
            request_id = config_json["id"]

            self.status[request_id] = status 
            
            print("Received config data:", config_json)

            return data_recording_config_grpc_pb2.ConfigResponse(message=f"Config-Meta Data received on Data Recording successfully, request_id: {request_id}")
        except json.JSONDecodeError as e:
            return data_recording_config_grpc_pb2.ConfigResponse(message=f"Invalid Config-Meta Data JSON File: {e}")

    def CheckStatus(self, request, context):
        global status
        return data_recording_config_grpc_pb2.StatusResponse(status=status)
    
    def stop_server():
        global server
        global server_status
        if server_status == "stop":
            server.stop(0)
            print("Server stopped successfully.")

def serve(port):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    data_recording_config_grpc_pb2_grpc.add_ConfigServiceServicer_to_server(ConfigServiceServicer(), server)
    server.add_insecure_port('[::]:'+str(port))
    server.start()
    print("Server started, listening on port "+str(port))
    server.wait_for_termination()
    #try:
    #    while True:
    #        time.sleep(86400)  # Keep the server running
    #except KeyboardInterrupt:
    #    server.stop(0)

# Function to start the server in a separate thread
def start_server(port):
    server_thread = threading.Thread(target=serve, args=(port,))
    server_thread.daemon = True
    server_thread.start()

if __name__ == '__main__':
    start_server(port=50061)
    serve(port=50061)

