"""Run against the original Clef-2 checkpoint and the released 50K pointer."""
import argparse
import http.client
import json


def check(port):
    def call(path, body, status=200):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            conn.request("POST", "/v1/" + path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            result = json.loads(response.read())
            assert response.status == status, result
            return result
        finally:
            conn.close()

    question = {"paid": {"type": "noul", "instructions": "Was the invoice paid?"}}
    paid = {"state": "Invoice A17 was paid in full on Monday.", "questions": question}
    unpaid = {"state": "Invoice A17 was not paid on Monday.", "questions": question}
    p = call("systemone", paid)["answers"]["paid"]["noul"]
    assert p > .9
    state = "承辦人是林以安，當天由周采薇主持。工作坊的名稱是港口邊的第二張桌子，地點在新竹。"
    fields = {"title": {"type": "text", "instructions": "工作坊的完整名稱"},
              "host": {"type": "text", "instructions": "當天實際主持人的姓名"}}
    result = call("clairic", {"state": state, "fields": fields})
    assert result["head"] == "pointer-v2" and result["usage"]["passes"] == 1
    for key, name in (("title", "港口邊的第二張桌子"), ("host", "周采薇")):
        answer = result["answers"][key]
        assert answer["value"] == state[slice(*answer["span"])] == name, answer
    call("clairic", {"state": state, "fields": {"bad": {"type": "duration"}}}, 400)
    assert call("systemone", unpaid)["answers"]["paid"]["noul"] < .1
    assert abs(call("systemone", paid)["answers"]["paid"]["noul"] - p) < 1e-5
    print("Clef-2 live checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8081)
    check(parser.parse_args().port)
