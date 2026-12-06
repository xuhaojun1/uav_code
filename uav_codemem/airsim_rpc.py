"""Minimal synchronous AirSim MessagePack-RPC transport (no legacy Tornado dependency)."""

import socket
import threading

import msgpack


class AirSimRPC:
    def __init__(self, host="127.0.0.1", port=41451, timeout=30.0):
        self.socket = socket.create_connection((host, port), timeout=timeout)
        self.socket.settimeout(timeout)
        self.unpacker = msgpack.Unpacker(raw=False, strict_map_key=False, max_buffer_size=64 * 1024 * 1024)
        self.lock = threading.Lock()
        self.message_id = 0

    def call(self, method, *args):
        with self.lock:
            self.message_id += 1
            message_id = self.message_id
            self.socket.sendall(msgpack.packb([0, message_id, method, list(args)], use_bin_type=True))
            while True:
                for response in self.unpacker:
                    if not isinstance(response, list) or len(response) != 4 or response[0] != 1:
                        raise RuntimeError("Invalid MessagePack-RPC response")
                    if response[1] != message_id:
                        raise RuntimeError("RPC response id mismatch")
                    if response[2] is not None:
                        raise RuntimeError(f"AirSim {method}: {response[2]}")
                    return response[3]
                data = self.socket.recv(262144)
                if not data:
                    raise ConnectionError("AirSim closed connection")
                self.unpacker.feed(data)

    def close(self):
        self.socket.close()


def xyz(vector):
    return [float(vector[key]) for key in ["x_val", "y_val", "z_val"]]


def xyzw(quaternion):
    return [float(quaternion[key]) for key in ["x_val", "y_val", "z_val", "w_val"]]
