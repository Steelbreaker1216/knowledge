from pymilvus import MilvusClient

import os

# 本地 Docker 部署，端口见 docker-compose.yml 的 MILVUS_PORT
MILVUS_URI = os.getenv("MILVUS_URL", "http://127.0.0.1:19530")

client = MilvusClient(uri=MILVUS_URI)
print('当前状态:', client.get_load_state(collection_name='kb_item_names_v1'))
client.release_collection(collection_name='kb_item_names_v1')
import time
time.sleep(3)
print('释放完成，开始加载...')
client.load_collection(collection_name='kb_item_names_v1')
client.wait_for_loading_collection(collection_name='kb_item_names_v1', timeout=180)
print('最终状态:', client.get_load_state(collection_name='kb_item_names_v1'))
