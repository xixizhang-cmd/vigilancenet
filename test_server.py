import socket
import json
import threading

def handle_client(client_socket, client_address):
    """处理单个客户端连接"""
    try:
        print(f"\n[服务器] 新客户端连接: {client_address}")
        
        # 1. 接收客户端身份信息
        data = client_socket.recv(1024).decode('utf-8')
        if not data:
            print(f"[服务器] 客户端 {client_address} 未发送数据")
            return
        
        identity = json.loads(data.strip())
        client_type = identity.get('type', 'unknown')
        print(f"[服务器] 客户端类型: {client_type}")
        
        # 2. 发送注册成功响应
        response = {
            "status": "success",
            "message": f"{client_type} client registered"
        }
        response_bytes = (json.dumps(response, ensure_ascii=False) + '\n').encode('utf-8')
        client_socket.sendall(response_bytes)
        print(f"[服务器] 已向 {client_type} 发送注册确认")
        
        # 3. 持续接收客户端发送的数据
        message_count = 0
        while True:
            data = client_socket.recv(1024).decode('utf-8')
            if not data:
                print(f"[服务器] 客户端 {client_type} 断开连接")
                break
            
            # 解析接收到的消息
            try:
                message = json.loads(data.strip())
                value = message.get('value')
                message_count += 1
                
                # 打印接收到的数据
                if client_type == 'alertness':
                    print(f"[服务器] 收到 {client_type} 数据 #{message_count}: PERCLOS={value}")
                elif client_type == 'cog_load':
                    print(f"[服务器] 收到 {client_type} 数据 #{message_count}: 认知负荷={value}")
                else:
                    print(f"[服务器] 收到 {client_type} 数据 #{message_count}: {message}")
                    
            except json.JSONDecodeError as e:
                print(f"[服务器] JSON解析错误: {e}")
                
    except Exception as e:
        print(f"[服务器] 处理客户端时出错: {e}")
    finally:
        client_socket.close()
        print(f"[服务器] 客户端 {client_address} 连接已关闭，共接收 {message_count} 条消息")


def start_server(host='127.0.0.1', port=8888):
    """启动TCP服务器"""
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server_socket.bind((host, port))
        server_socket.listen(5)
        print("=" * 60)
        print(f"[服务器] 测试服务器已启动")
        print(f"[服务器] 监听地址: {host}:{port}")
        print(f"[服务器] 等待客户端连接...")
        print("=" * 60)
        
        while True:
            client_socket, client_address = server_socket.accept()
            # 为每个客户端创建新线程
            client_thread = threading.Thread(
                target=handle_client, 
                args=(client_socket, client_address)
            )
            client_thread.daemon = True
            client_thread.start()
            
    except KeyboardInterrupt:
        print("\n[服务器] 服务器正在关闭...")
    except Exception as e:
        print(f"[服务器] 服务器错误: {e}")
    finally:
        server_socket.close()
        print("[服务器] 服务器已关闭")


if __name__ == '__main__':
    start_server()

