import json
from fastapi import FastAPI
app=FastAPI()
@app.get('/api/tags')
def tags():
    return {"models":[{"name":"qwen3-vl:4b-instruct"}]}
@app.post('/api/chat')
def chat(body:dict):
    assert body['model']=='qwen3-vl:4b-instruct' and not body['stream']
    assert body['messages'][0]['images'][0]
    cells=[dict(state='UNCERTAIN' if i==1 else 'OPENED' if i<=30 else 'UNOPENED',
                value=i if 2<=i<=30 else None) for i in range(1,41)]
    return {"message":{"content":json.dumps(dict(rows=5,cols=8,cells=cells))}}
