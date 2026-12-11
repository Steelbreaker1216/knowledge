import httpx
resp = httpx.get("https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp", timeout=10)
print(resp.status_code, resp.text[:200])
