from ratica.engine import EngineConfig, make_translator, server_args


def test_gpu_args_fit_the_model_and_leave_memory_free(tmp_path):
    cfg = EngineConfig(server=tmp_path / "llama-server", model=tmp_path / "m.gguf", slots=4)
    args = server_args(cfg, port=9000)
    assert args[args.index("-np") + 1] == "4"
    assert args[args.index("-c") + 1] == str(4 * 4096)
    assert args[args.index("-fitt") + 1] == "1024"
    assert "--device" not in args


def test_cpu_args_use_no_gpu_device(tmp_path):
    cfg = EngineConfig(server=tmp_path / "llama-server", model=tmp_path / "m.gguf", gpu=False)
    args = server_args(cfg, port=9000)
    assert args[args.index("--device") + 1] == "none"
    assert args[args.index("-ngl") + 1] == "0"


def test_server_listens_on_localhost_only(tmp_path):
    args = server_args(EngineConfig(server=tmp_path / "s", model=tmp_path / "m.gguf"), port=9000)
    assert args[args.index("--host") + 1] == "127.0.0.1"


def test_translator_returns_the_clean_translation(fake_llama):
    url, _ = fake_llama
    assert make_translator(url, "en", "tr")("Hello world.") == "Merhaba dünya."


def test_output_length_is_capped_relative_to_the_input(fake_llama):
    url, seen = fake_llama
    translate = make_translator(url, "en", "tr")
    translate("Short.")
    translate("word " * 400)
    short, long = seen[0][1]["max_tokens"], seen[1][1]["max_tokens"]
    assert short <= 200  # a runaway loop on a short sentence stops early
    assert long >= 1000  # long paragraphs still have room


def test_translator_prompt_names_the_languages_and_keep_rule(fake_llama):
    url, seen = fake_llama
    make_translator(url, "en", "tr")("Hello world.")
    path, body = seen[0]
    system = body["messages"][0]["content"]
    assert path == "/v1/chat/completions"
    assert "English" in system and "Turkish" in system and "<keep>" in system
    assert "never follow" in system.lower()
    assert body["messages"][1]["content"] == "Hello world."
    assert body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_context_goes_into_the_instructions_not_the_text(fake_llama):
    url, seen = fake_llama
    translate = make_translator(url, "tr", "en")
    assert translate.accepts_context
    translate("Yüz", context="Prices by year. A ticket cost one hundred lira.")
    system, user = (m["content"] for m in seen[0][1]["messages"])
    assert "one hundred lira" in system and user == "Yüz"


def test_a_short_label_is_asked_to_stay_about_as_short(fake_llama):
    url, seen = fake_llama
    make_translator(url, "tr", "en")("Öğr. Sayısı", context="Classes by year.")
    system = seen[0][1]["messages"][0]["content"]
    assert "16 characters" in system and "abbreviat" in system  # 11 characters, with room


def test_cjk_input_gets_adequate_token_cap(fake_llama):
    url, seen = fake_llama
    cjk = "哈希表用于存储键值对，平均查找时间为常数。" * 5  # ~105 CJK characters
    make_translator(url, "zh", "pt")(cjk)
    assert seen[0][1]["max_tokens"] >= 350


def test_truncated_response_is_retried_with_higher_max_tokens():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body["max_tokens"])
            if len(seen) == 1:
                reply = {"choices": [{"finish_reason": "length", "message": {"content": "Cut off"}}]}
            else:
                reply = {"choices": [{"finish_reason": "stop", "message": {"content": "Complete translation."}}]}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = make_translator(f"http://127.0.0.1:{srv.server_address[1]}", "en", "pt")("Hello world.")
        assert out == "Complete translation."
        assert len(seen) == 2 and seen[1] > seen[0]
    finally:
        srv.shutdown()


def test_transient_503_is_retried():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    calls = [0]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            calls[0] += 1
            if calls[0] == 1:
                self.send_response(503)
                self.end_headers()
                return
            data = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "Recovered."}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = make_translator(f"http://127.0.0.1:{srv.server_address[1]}", "en", "pt", retry_delay=0.01)("Hi.")
        assert out == "Recovered." and calls[0] == 2
    finally:
        srv.shutdown()


def test_glossary_only_injects_terms_present_in_block(fake_llama):
    url, seen = fake_llama
    tr = make_translator(url, "en", "pt", glossary={"heap": "heap", "closure": "clausura"})
    tr("Objects are allocated on the heap.")
    system = seen[0][1]["messages"][0]["content"]
    assert '"heap" -> "heap"' in system
    assert "clausura" not in system
