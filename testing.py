import carla

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
print(client.get_available_maps()) # 获取所有可使用地图名

# world = client.get_world()
# 加载指定城镇地图（例如Town01）
world = client.load_world('Town05')  # 替换为所需地图名称

print(world.get_map()) # 获取当前使用地图名
