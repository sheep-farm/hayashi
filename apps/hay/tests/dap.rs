use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct DapSession {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    child: Child,
    seq: i64,
    closed: bool,
}

impl Drop for DapSession {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl DapSession {
    fn spawn(script: &str) -> (Self, std::path::PathBuf) {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("hay_dap_test_{ts}.hay"));
        std::fs::write(&tmp, script).unwrap();

        let bin = env!("CARGO_BIN_EXE_hay");
        let mut child = Command::new(bin)
            .arg("dap")
            .arg(&tmp)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();

        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());

        (
            Self {
                stdin,
                stdout,
                child,
                seq: 0,
                closed: false,
            },
            tmp,
        )
    }

    fn next_seq(&mut self) -> i64 {
        self.seq += 1;
        self.seq
    }

    fn send(&mut self, command: &str, arguments: &str) {
        let seq = self.next_seq();
        let body = if arguments.is_empty() {
            format!("{{\"seq\":{seq},\"type\":\"request\",\"command\":\"{command}\"}}")
        } else {
            format!(
                "{{\"seq\":{seq},\"type\":\"request\",\"command\":\"{command}\",\"arguments\":{arguments}}}"
            )
        };
        let header = format!("Content-Length: {}\r\n\r\n{}", body.len(), body);
        self.stdin.write_all(header.as_bytes()).unwrap();
        self.stdin.flush().unwrap();
    }

    fn read(&mut self) -> String {
        let mut header = String::new();
        loop {
            header.clear();
            if self.stdout.read_line(&mut header).unwrap() == 0 {
                panic!("EOF while reading DAP header");
            }
            if header == "\r\n" || header == "\n" {
                continue;
            }
            break;
        }
        let len = header
            .trim()
            .strip_prefix("Content-Length: ")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| panic!("invalid DAP header: {header:?}"));
        // Consume the empty line after the header.
        let mut blank = String::new();
        self.stdout.read_line(&mut blank).unwrap();
        let mut body = vec![0u8; len];
        self.stdout.read_exact(&mut body).unwrap();
        String::from_utf8(body).unwrap()
    }

    fn wait_for(&mut self, needle: &str, attempts: usize) -> String {
        for _ in 0..attempts {
            let msg = self.read();
            if msg.contains(needle) {
                return msg;
            }
        }
        panic!("did not find {needle} in DAP output");
    }

    fn close(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.closed = true;
    }
}

#[test]
fn dap_breakpoint_and_variables() {
    let (mut session, _tmp) = DapSession::spawn("let x = 1\nlet y = 2\nlet z = x + y\n");

    session.send("initialize", "");
    session.send(
        "setBreakpoints",
        &json!({
            "source": {"path": _tmp.to_string_lossy()},
            "breakpoints": [{"line": 3}]
        })
        .to_string(),
    );
    session.send(
        "launch",
        &json!({
            "request": "launch",
            "name": "test",
            "program": _tmp.to_string_lossy()
        })
        .to_string(),
    );
    session.send("configurationDone", "");

    let stopped = session.wait_for("\"event\":\"stopped\"", 100);
    assert!(stopped.contains("\"reason\":\"breakpoint\""));

    session.send("variables", "{\"variablesReference\":1}");
    let vars = session.wait_for("\"command\":\"variables\"", 100);
    assert!(vars.contains("\"name\":\"x\""));
    assert!(vars.contains("\"value\":\"1\""));
    assert!(vars.contains("\"name\":\"y\""));
    assert!(vars.contains("\"value\":\"2\""));

    session.send("evaluate", "{\"expression\":\"x + y\"}");
    let eval = session.wait_for("\"command\":\"evaluate\"", 100);
    assert!(eval.contains("\"result\":\"3\""));
    assert!(eval.contains("\"type\":\"Int\""));

    session.send("continue", "");
    session.wait_for("\"event\":\"terminated\"", 100);
    session.send("disconnect", "");
    session.close();
}

#[test]
fn dap_runs_to_completion_without_breakpoints() {
    let (mut session, _tmp) = DapSession::spawn("let a = 10\n");

    session.send("initialize", "");
    session.send(
        "launch",
        &json!({
            "request": "launch",
            "name": "test",
            "program": _tmp.to_string_lossy()
        })
        .to_string(),
    );
    session.send("configurationDone", "");

    session.wait_for("\"event\":\"terminated\"", 100);
    session.send("disconnect", "");
    session.close();
}

#[test]
fn dap_breakpoint_inside_expression_block() {
    let (mut session, _tmp) = DapSession::spawn("let df = {\n  raw = 1\n  raw\n}\n");

    session.send("initialize", "");
    session.send(
        "setBreakpoints",
        &json!({
            "source": {"path": _tmp.to_string_lossy()},
            "breakpoints": [{"line": 3}]
        })
        .to_string(),
    );
    session.send(
        "launch",
        &json!({
            "request": "launch",
            "name": "test",
            "program": _tmp.to_string_lossy()
        })
        .to_string(),
    );
    session.send("configurationDone", "");

    let stopped = session.wait_for("\"event\":\"stopped\"", 100);
    assert!(stopped.contains("\"reason\":\"breakpoint\""));

    session.send("variables", "{\"variablesReference\":1}");
    let vars = session.wait_for("\"command\":\"variables\"", 100);
    assert!(vars.contains("\"name\":\"raw\""));
    assert!(vars.contains("\"value\":\"1\""));

    session.send("continue", "");
    session.wait_for("\"event\":\"terminated\"", 100);
    session.send("disconnect", "");
    session.close();
}

#[test]
fn dap_function_call_variables() {
    let script = "fn f(val) {\n    let y = val + 1\n    return y\n}\n\nlet a = 10\nlet b = f(a)\n";
    let (mut session, _tmp) = DapSession::spawn(script);

    session.send("initialize", "");
    session.send(
        "setBreakpoints",
        &json!({
            "source": {"path": _tmp.to_string_lossy()},
            "breakpoints": [{"line": 2}]
        })
        .to_string(),
    );
    session.send(
        "launch",
        &json!({
            "request": "launch",
            "name": "test",
            "program": _tmp.to_string_lossy()
        })
        .to_string(),
    );
    session.send("configurationDone", "");

    let stopped = session.wait_for("\"event\":\"stopped\"", 100);
    assert!(stopped.contains("\"reason\":\"breakpoint\""));

    // request stack trace and scopes for the function frame (id=1)
    session.send("stackTrace", "{\"threadId\":1}");
    let _stack = session.wait_for("\"command\":\"stackTrace\"", 100);

    session.send("scopes", "{\"frameId\":1}");
    let scopes = session.wait_for("\"command\":\"scopes\"", 100);
    // Extract the first variablesReference (locals) from the scopes response.
    let locals_ref = scopes
        .split("\"variablesReference\":")
        .nth(1)
        .and_then(|s| s.split(',').next().or_else(|| s.split('}').next()))
        .expect("locals variablesReference")
        .trim_matches(|c| c == ' ' || c == '}' || c == ']' || c == '\"')
        .parse::<i64>()
        .expect("variablesReference is integer");

    session.send(
        "variables",
        &format!("{{\"variablesReference\":{}}}", locals_ref),
    );
    let vars = session.wait_for("\"command\":\"variables\"", 100);
    assert!(
        vars.contains("\"name\":\"val\""),
        "function parameter 'val' should be visible in locals: {vars}"
    );

    session.send("continue", "");
    session.wait_for("\"event\":\"terminated\"", 100);
    session.send("disconnect", "");
    session.close();
}

#[test]
fn dap_debug_session_registers_ml_plugin() {
    let script = "let v = ml::embed(\"x\", dims=4)\nlet w = ml::cosine(v, v)\n";
    let (mut session, _tmp) = DapSession::spawn(script);

    session.send("initialize", "");
    session.send(
        "setBreakpoints",
        &json!({
            "source": {"path": _tmp.to_string_lossy()},
            "breakpoints": [{"line": 2}]
        })
        .to_string(),
    );
    session.send(
        "launch",
        &json!({
            "request": "launch",
            "name": "test",
            "program": _tmp.to_string_lossy()
        })
        .to_string(),
    );
    session.send("configurationDone", "");

    let stopped = session.wait_for("\"event\":\"stopped\"", 100);
    assert!(stopped.contains("\"reason\":\"breakpoint\""));

    session.send("variables", "{\"variablesReference\":1}");
    let vars = session.wait_for("\"command\":\"variables\"", 100);
    assert!(
        vars.contains("\"name\":\"v\""),
        "ml::embed result should be visible in debug locals: {vars}"
    );

    session.send("evaluate", "{\"expression\":\"ml::cosine(ml::embed(\\\"a\\\", dims=4), ml::embed(\\\"b\\\", dims=4))\"}");
    let eval = session.wait_for("\"command\":\"evaluate\"", 100);
    assert!(
        !eval.contains("not found"),
        "ml namespace should resolve in debug evaluate: {eval}"
    );

    session.send("continue", "");
    session.wait_for("\"event\":\"terminated\"", 100);
    session.send("disconnect", "");
    session.close();
}

#[test]
fn dap_print_output_event() {
    let script = "let a = 10\nprint(\"hello\")\nlet b = a + 1\n";
    let (mut session, _tmp) = DapSession::spawn(script);

    session.send("initialize", "");
    session.send(
        "setBreakpoints",
        &json!({
            "source": {"path": _tmp.to_string_lossy()},
            "breakpoints": [{"line": 2}]
        })
        .to_string(),
    );
    session.send(
        "launch",
        &json!({
            "request": "launch",
            "name": "test",
            "program": _tmp.to_string_lossy()
        })
        .to_string(),
    );
    session.send("configurationDone", "");

    session.wait_for("\"event\":\"stopped\"", 100);

    session.send("continue", "");
    let output = session.wait_for("\"event\":\"output\"", 100);
    assert!(
        output.contains("\"category\":\"stdout\""),
        "output category should be stdout: {output}"
    );
    assert!(
        output.contains("hello"),
        "output should contain 'hello': {output}"
    );

    session.wait_for("\"event\":\"terminated\"", 100);
    session.send("disconnect", "");
    session.close();
}
