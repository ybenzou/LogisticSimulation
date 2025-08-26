# app.py（只展示变化部分）
from flask import Flask, request, jsonify, send_from_directory
from typing import List, Tuple
from model_multi import TransportModelMulti
from config_sim import (POI_START, POI_WAYPOINT, POI_END)

app = Flask(__name__, static_url_path="/static", static_folder="static")
model = TransportModelMulti()

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/pois", methods=["GET"])
def pois():
    return jsonify({"ok": True, "pois": [POI_START, POI_WAYPOINT, POI_END]})

# 新：加载“路线集合”
@app.route("/load_routes", methods=["POST"])
def load_routes():
    data = request.get_json(force=True)
    base_full = data.get("base_full")              # [[lon,lat],...]
    leg0_hzmb = data.get("leg0_hzmb")              # or None
    leg1_alts = data.get("leg1_alts", [])          # list of [[lon,lat],...]
    if not base_full or len(base_full) < 2:
        return jsonify({"ok": False, "msg": "base_full invalid"}), 400

    model.set_routes(base_full, leg0_hzmb=leg0_hzmb, leg1_alts=leg1_alts)
    model.set_params(speed_kmh=data.get("speed_kmh"), dt_s=data.get("dt_s"))
    return jsonify({"ok": True})

@app.route("/init_multi", methods=["POST"])
def init_multi():
    model.build_schedule()
    return jsonify({"ok": True})

@app.route("/config", methods=["POST"])
def config():
    data = request.get_json(force=True)
    model.set_params(speed_kmh=data.get("speed_kmh"), dt_s=data.get("dt_s"))
    return jsonify({"ok": True})

@app.route("/step", methods=["POST"])
def step():
    model.step()
    snap = model.snapshot(); snap["ok"] = True
    return jsonify(snap)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
