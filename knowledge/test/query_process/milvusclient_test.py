# from pymilvus import MilvusClient
# client = MilvusClient(uri="http://192.168.10.160:19530")
# print(client.list_collections()) # 尝试列出所有集合


from pymilvus import MilvusClient
import time
client = MilvusClient(uri='http://192.168.10.160:19530')
print('当前状态:', client.get_load_state(collection_name='kb_item_names_v1'))
client.release_collection(collection_name='kb_item_names_v1')
time.sleep(3)
print('释放完成，开始加载...')
client.load_collection(collection_name='kb_item_names_v1')
client.wait_for_loading_collection(collection_name='kb_item_names_v1', timeout=180)
print('最终状态:', client.get_load_state(collection_name='kb_item_names_v1'))
