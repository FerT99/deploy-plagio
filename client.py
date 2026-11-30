import json
import sys

import requests

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")

body = {
    "code_a": "int main(){ int n,s=0; cin>>n; for(int i=0;i<n;i++){ if(i%2==0) s+=i; } cout<<s; }",
    "code_b": "int main(){ int t=0,m; cin>>m; for(int k=0;k<m;k++){ if(k%2==0) t+=k; } cout<<t; }",
}
response = requests.post(f"{URL}/score", json=body, timeout=120)
response.raise_for_status()
print(json.dumps(response.json(), indent=2, ensure_ascii=False))
