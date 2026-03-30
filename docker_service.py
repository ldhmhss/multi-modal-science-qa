#!/usr/bin/env python3
"""
本项目 Docker 服务控制脚本（中文交互版）

用法：
  python docker_service.py
  python docker_service.py 启动 [--build]
  python docker_service.py 临时停止
  python docker_service.py 下线
  python docker_service.py 状态
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CONTROL_PS1 = PROJECT_ROOT / "scripts" / "service_control.ps1"
PUBLIC_URL_FILE = PROJECT_ROOT / "logs" / "public_url.txt"
TUNNEL_PID_FILE = PROJECT_ROOT / "logs" / "cloudflared.pid"
TUNNEL_OUT_LOG = PROJECT_ROOT / "logs" / "cloudflared_quick_tunnel.out.log"
TUNNEL_ERR_LOG = PROJECT_ROOT / "logs" / "cloudflared_quick_tunnel.err.log"
ENV_FILE = PROJECT_ROOT / ".env"
DNS_PROPAGATION_WAIT_SECONDS = 45
DNS_PROPAGATION_CHECK_INTERVAL_SECONDS = 5
PUBLIC_DNS_CANDIDATES = ("223.5.5.5", "119.29.29.29", "8.8.8.8")
LOCAL_BASE_URL = "http://127.0.0.1:8000"
LAST_PS_ACTION_OUTPUT = ""
TRY_CLOUDFLARE_URL_RE = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com", re.IGNORECASE)


def run_ps_action(
    action: str,
    build: bool = False,
    down: bool = False,
    progress_label: str | None = None,
    expected_seconds: int = 120,
    timeout_seconds: int | None = None,
) -> int:
    global LAST_PS_ACTION_OUTPUT
    if not CONTROL_PS1.exists():
        print(f"[错误] 未找到脚本：{CONTROL_PS1}")
        return 1

    cmd = build_ps_command(action=action, build=build, down=down)

    stop_event = threading.Event()
    progress_thread: threading.Thread | None = None
    if progress_label:
        progress_thread = threading.Thread(
            target=show_progress_bar,
            args=(stop_event, progress_label, expected_seconds),
            daemon=True,
        )
        progress_thread.start()

    try:
        try:
            result = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                text=True,
                encoding="utf-8",
                errors="ignore",
            )
            LAST_PS_ACTION_OUTPUT = result.stdout or ""
        except subprocess.TimeoutExpired:
            LAST_PS_ACTION_OUTPUT = "[错误] 执行超时。"
            return 124
    finally:
        if progress_thread:
            stop_event.set()
            progress_thread.join(timeout=2)
            print("")

    return result.returncode


def run_ps_action_capture(
    action: str,
    *,
    build: bool = False,
    down: bool = False,
    timeout_seconds: int = 60,
) -> tuple[int, str]:
    if not CONTROL_PS1.exists():
        return 1, f"[错误] 未找到脚本：{CONTROL_PS1}"
    cmd = build_ps_command(action=action, build=build, down=down)
    try:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
    except subprocess.TimeoutExpired:
        return 124, "[错误] 状态检查超时。"
    return result.returncode, result.stdout or ""


def build_ps_command(action: str, *, build: bool, down: bool) -> list[str]:
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(CONTROL_PS1),
        "-Action",
        action,
    ]
    if build:
        cmd.append("-Build")
    if down:
        cmd.append("-Down")
    return cmd


def print_last_ps_failure(max_lines: int = 30) -> None:
    text = (LAST_PS_ACTION_OUTPUT or "").strip()
    if not text:
        return
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        return
    tail = lines[-max_lines:]
    print("失败详情（来自 service_control.ps1）：")
    for line in tail:
        print(line)


def show_progress_bar(stop_event: threading.Event, label: str, expected_seconds: int) -> None:
    spinner = ["|", "/", "-", "\\"]
    start_time = time.time()
    index = 0
    total = 24
    safe_expected = max(expected_seconds, 1)
    over_expected_notified = False

    while not stop_event.is_set():
        elapsed = int(time.time() - start_time)
        percent = min(95, int(elapsed * 100 / safe_expected))
        filled = int(total * percent / 100)
        bar = "#" * filled + "-" * (total - filled)
        mark = spinner[index % len(spinner)]

        if elapsed > safe_expected and not over_expected_notified:
            print("\n提示：已超过预估时间，任务仍在执行中，请继续等待。")
            over_expected_notified = True

        print(
            f"\r{label} {mark} [{bar}] {percent}%（已用 {elapsed}s）",
            end="",
            flush=True,
        )
        index += 1
        stop_event.wait(1)


def read_public_url() -> str | None:
    if not PUBLIC_URL_FILE.exists():
        url = _read_public_url_from_logs_if_tunnel_alive()
        if url:
            try:
                PUBLIC_URL_FILE.write_text(url, encoding="utf-8")
            except Exception:
                pass
        return url
    url = PUBLIC_URL_FILE.read_text(encoding="utf-8", errors="ignore").strip()
    if url:
        return url
    fallback = _read_public_url_from_logs_if_tunnel_alive()
    if fallback:
        try:
            PUBLIC_URL_FILE.write_text(fallback, encoding="utf-8")
        except Exception:
            pass
    return fallback


def _read_public_url_from_logs_if_tunnel_alive() -> str | None:
    if not TUNNEL_PID_FILE.exists():
        return None
    for log_path in (TUNNEL_OUT_LOG, TUNNEL_ERR_LOG):
        if not log_path.exists():
            continue
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        matches = TRY_CLOUDFLARE_URL_RE.findall(text)
        if matches:
            return matches[-1].rstrip("/")
    return None


def read_config_value(name: str) -> str | None:
    env_direct = os_environ_get(name)
    if env_direct:
        return env_direct.strip()
    if not ENV_FILE.exists():
        return None
    prefix = f"{name}="
    for raw in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(prefix):
            continue
        value = line[len(prefix):].strip().strip("'\"")
        return value or None
    return None


def config_bool(name: str, default: bool = False) -> bool:
    raw = read_config_value(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


def os_environ_get(name: str) -> str | None:
    try:
        import os

        value = os.environ.get(name)
        return value if value else None
    except Exception:
        return None


def get_tunnel_mode_and_hostname() -> tuple[str, str | None]:
    token = read_config_value("CF_TUNNEL_TOKEN")
    hostname = read_config_value("CF_TUNNEL_HOSTNAME")
    if token:
        return "named", hostname
    return "quick", hostname


def extract_hostname(url: str) -> str:
    parsed = urlparse(url if "://" in url else f"https://{url}")
    return (parsed.hostname or "").strip()


def can_resolve_hostname(hostname: str, timeout_seconds: float = 3.0) -> bool:
    host = (hostname or "").strip()
    if not host:
        return False
    previous_timeout = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(timeout_seconds)
        socket.getaddrinfo(host, 443)
        return True
    except Exception:
        return False
    finally:
        socket.setdefaulttimeout(previous_timeout)


def run_quick_cmd(cmd: list[str], timeout_seconds: int = 20) -> int:
    try:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_seconds,
        )
        return result.returncode
    except Exception:
        return 1


def run_quick_cmd_capture(cmd: list[str], timeout_seconds: int = 20) -> tuple[int, str]:
    try:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        return result.returncode, result.stdout or ""
    except Exception:
        return 1, ""


def resolve_compose_prefix_args() -> list[str]:
    base_file = PROJECT_ROOT / "docker-compose.yml"
    dev_file = PROJECT_ROOT / "docker-compose.dev.yml"
    mode = (read_config_value("DOCKER_COMPOSE_MODE") or "dev").strip().lower()

    args = ["compose", "-f", str(base_file)]
    if mode not in {"prod", "production"} and dev_file.exists():
        args += ["-f", str(dev_file)]
    return args


def get_compose_service_states() -> dict[str, dict[str, str]]:
    docker_cmd = ["docker", *resolve_compose_prefix_args(), "ps", "--format", "json"]
    rc, output = run_quick_cmd_capture(docker_cmd, timeout_seconds=20)
    if rc != 0 or not output.strip():
        return {}

    states: dict[str, dict[str, str]] = {}
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        service = str(row.get("Service", "")).strip()
        if not service:
            continue
        states[service] = {
            "state": str(row.get("State", "")).strip().lower(),
            "health": str(row.get("Health", "")).strip().lower(),
            "status": str(row.get("Status", "")).strip(),
        }
    return states


def get_rag_runtime_hint() -> str:
    states = get_compose_service_states()
    rag = states.get("rag-api")
    if rag:
        state = rag.get("state", "")
        health = rag.get("health", "")
        if state in {"running", "created", "restarting"}:
            if health in {"starting", "unhealthy"} or state != "running":
                return "starting"
            return "running"
        return "down"

    # rag-api 还没出现时，如果其他 compose 服务已经在跑，通常表示仍在启动流程中。
    for service_state in states.values():
        state = (service_state.get("state", "") or "").strip().lower()
        if state in {"running", "created", "restarting"}:
            return "starting"
    return "down"


def can_resolve_hostname_via_server(hostname: str, dns_server: str, timeout_seconds: int = 10) -> bool:
    host = (hostname or "").strip()
    server = (dns_server or "").strip()
    if not host or not server:
        return False
    ps_script = (
        f"try {{ Resolve-DnsName -Name '{host}' -Server '{server}' -Type A -ErrorAction Stop | Out-Null; exit 0 }} "
        "catch { exit 1 }"
    )
    rc = run_quick_cmd(
        ["powershell", "-NoProfile", "-Command", ps_script],
        timeout_seconds=timeout_seconds,
    )
    return rc == 0


def get_connected_interface_aliases() -> list[str]:
    ps_script = (
        "Get-NetIPConfiguration | "
        "Where-Object { $_.NetAdapter.Status -eq 'Up' -and $_.IPv4DefaultGateway -ne $null } | "
        "ForEach-Object { $_.InterfaceAlias }"
    )
    rc, output = run_quick_cmd_capture(
        ["powershell", "-NoProfile", "-Command", ps_script],
        timeout_seconds=12,
    )
    if rc != 0:
        return []
    aliases: list[str] = []
    for raw in output.splitlines():
        name = raw.strip()
        if not name:
            continue
        if name not in aliases:
            aliases.append(name)
    return aliases


def set_interface_dns_servers(interface_alias: str, primary_dns: str, secondary_dns: str) -> bool:
    alias = (interface_alias or "").strip()
    if not alias:
        return False
    commands = [
        ["netsh", "interface", "ip", "set", "dns", f"name={alias}", "static", primary_dns, "primary"],
        ["netsh", "interface", "ip", "add", "dns", f"name={alias}", secondary_dns, "index=2"],
    ]
    for cmd in commands:
        rc = run_quick_cmd(cmd, timeout_seconds=25)
        if rc != 0:
            return False
    return True


def try_switch_dns_for_active_interfaces(primary_dns: str, secondary_dns: str) -> tuple[int, int]:
    aliases = get_connected_interface_aliases()
    if not aliases:
        print("  - 未识别到可用网卡，跳过自动切换 DNS。")
        return 0, 0

    ok_count = 0
    fail_count = 0
    for alias in aliases:
        if set_interface_dns_servers(alias, primary_dns, secondary_dns):
            ok_count += 1
            print(f"  - 已自动设置网卡 DNS：{alias} -> {primary_dns}, {secondary_dns}")
        else:
            fail_count += 1
            print(f"  - 设置网卡 DNS 失败：{alias}（可能需要管理员权限）")
    return ok_count, fail_count


def auto_fix_dns_once(hostname: str | None = None) -> bool:
    print("检测到 DNS 解析异常，正在尝试自动修复...")
    steps = [
        (["ipconfig", "/flushdns"], "刷新本机 DNS 缓存"),
        (["ipconfig", "/registerdns"], "重新注册 DNS"),
    ]
    for cmd, title in steps:
        rc = run_quick_cmd(cmd, timeout_seconds=30)
        if rc == 0:
            print(f"  - 已执行：{title}")
        else:
            print(f"  - 执行失败：{title}")

    host = (hostname or "").strip()
    if host:
        public_resolvable = any(can_resolve_hostname_via_server(host, dns) for dns in PUBLIC_DNS_CANDIDATES)
        if public_resolvable and not can_resolve_hostname(host):
            print("  - 检测到公网 DNS 可解析该域名，尝试自动切换系统 DNS...")
            ok_count, fail_count = try_switch_dns_for_active_interfaces(
                primary_dns=PUBLIC_DNS_CANDIDATES[0],
                secondary_dns=PUBLIC_DNS_CANDIDATES[1],
            )
            if ok_count > 0:
                run_quick_cmd(["ipconfig", "/flushdns"], timeout_seconds=30)
            elif fail_count > 0:
                print("  - 自动切换 DNS 未成功，后续仍会尝试刷新隧道。")
        elif not public_resolvable:
            print("  - 公网 DNS 当前也未解析到该域名，可能仍在传播。")

    # Give system resolver a short settle window.
    time.sleep(2)
    if not host:
        return True
    return can_resolve_hostname(host)


def wait_until_hostname_resolvable(hostname: str, max_wait_seconds: int) -> bool:
    host = (hostname or "").strip()
    if not host:
        return False
    deadline = time.time() + max(0, int(max_wait_seconds))
    while time.time() <= deadline:
        if can_resolve_hostname(host):
            return True
        time.sleep(DNS_PROPAGATION_CHECK_INTERVAL_SECONDS)
    return False


def post_start_dns_check_and_repair(url: str, tunnel_mode: str) -> None:
    host = extract_hostname(url)
    if not host:
        return

    if can_resolve_hostname(host):
        print("DNS 检查：正常（公网域名可解析）")
        return

    print(f"DNS 检查：当前不可解析 {host}，先等待传播 {DNS_PROPAGATION_WAIT_SECONDS}s...")
    if wait_until_hostname_resolvable(host, DNS_PROPAGATION_WAIT_SECONDS):
        print("DNS 检查：已恢复（传播完成后可解析）")
        return

    print(f"DNS 检查：异常（无法解析 {host}）")
    fixed = auto_fix_dns_once(host)

    if fixed or can_resolve_hostname(host):
        print("DNS 自动修复成功：公网域名已可解析。")
        return

    # For quick tunnel, we can refresh URL once.
    # For named tunnel, refreshing won't change hostname.
    general_dns_ok = can_resolve_hostname("cloudflare.com") or can_resolve_hostname("baidu.com")
    if general_dns_ok and tunnel_mode == "quick":
        print("本机 DNS 基本正常，正在自动刷新一次公网链接...")
        code = run_ps_action(
            "start",
            build=False,
            progress_label="刷新公网链接中",
            expected_seconds=40,
            timeout_seconds=180,
        )
        if code == 0:
            new_url = read_public_url()
            if new_url and can_resolve_hostname(extract_hostname(new_url)):
                print(f"公网链接已刷新成功：{new_url}")
                return
            if new_url:
                print(f"新链接已生成，但本机仍无法解析：{new_url}")
                new_host = extract_hostname(new_url)
                if new_host:
                    fixed_again = auto_fix_dns_once(new_host)
                    if fixed_again or can_resolve_hostname(new_host):
                        print(f"公网链接已恢复可解析：{new_url}")
                        return
            else:
                print("已尝试刷新公网链接，但未读取到新链接。")
        else:
            print("自动刷新公网链接失败。")

    print("自动修复未完全成功。建议：")
    print("1) 切换网卡 DNS 为 223.5.5.5 / 119.29.29.29")
    print("2) 关闭代理/VPN 后重试")
    print("3) 稍等 1-2 分钟后重试（Quick Tunnel 有时需要传播时间）")
    print("4) 执行：python docker_service.py 状态")


def start_async_dns_check(url: str, tunnel_mode: str) -> None:
    def _worker() -> None:
        try:
            post_start_dns_check_and_repair(url, tunnel_mode=tunnel_mode)
        except Exception:
            # DNS check is best-effort and should not impact startup UX.
            pass

    threading.Thread(target=_worker, daemon=True).start()


def start_async_access_warmup(public_url: str | None) -> None:
    targets = [
        f"{LOCAL_BASE_URL}/live",
        f"{LOCAL_BASE_URL}/",
        f"{LOCAL_BASE_URL}/data",
        f"{LOCAL_BASE_URL}/data/view",
    ]
    if public_url:
        base = public_url.rstrip("/")
        targets += [f"{base}/live", f"{base}/", f"{base}/data", f"{base}/data/view"]

    def _worker() -> None:
        for _ in range(2):
            for target in targets:
                try:
                    with urllib.request.urlopen(target, timeout=4):
                        pass
                except Exception:
                    continue

    threading.Thread(target=_worker, daemon=True).start()


def print_success_urls() -> None:
    tunnel_enabled = config_bool("ENABLE_PUBLIC_TUNNEL", default=False)
    url = read_public_url() if tunnel_enabled else None
    tunnel_mode, configured_hostname = get_tunnel_mode_and_hostname()
    print("\n服务已启动。")
    print(f"本机访问地址：{LOCAL_BASE_URL}/")
    if tunnel_enabled:
        print(f"隧道模式：{'命名隧道' if tunnel_mode == 'named' else 'Quick Tunnel'}")
        if tunnel_mode == "named" and configured_hostname:
            print(f"固定域名：https://{configured_hostname}")
        if url:
            print(f"公网访问链接：{url}")
            print("DNS 检查：后台进行中（不阻塞启动）。")
            start_async_dns_check(url, tunnel_mode=tunnel_mode)
        else:
            print("公网访问链接：暂未就绪，可稍后执行：python docker_service.py 状态")
    else:
        print("隧道模式：已禁用（ENABLE_PUBLIC_TUNNEL=true 可开启）")
        print("公网访问链接：未启用")
    start_async_access_warmup(url)


def do_start(build: bool = False) -> int:
    if build:
        print("正在启动服务（包含镜像重建），这一步可能需要较长时间...")
    else:
        print("正在启动服务，请稍候...")

    code = run_ps_action(
        "start",
        build=build,
        progress_label="启动中",
        expected_seconds=480 if build else 120,
        # 非 build 启动给定硬超时，避免进度条无上限长时间卡住。
        timeout_seconds=None if build else 240,
    )

    if code == 124:
        if is_local_service_running():
            print("检测到服务已可访问（达到等待上限时自动检查）。")
            print_success_urls()
            return 0
        hint = get_rag_runtime_hint()
        if hint in {"starting", "running"}:
            print("检测到容器已启动，接口仍在预热，继续等待本机健康检查...")
            local_ok, probe_detail = wait_local_service_ready(max_wait_seconds=60, interval_seconds=2)
            if local_ok:
                print(f"本机健康检查：通过（{probe_detail}）")
                print_success_urls()
                return 0
        print("[错误] 启动等待超时：可能构建很慢，或 Docker/网络异常。")
        print_last_ps_failure(max_lines=20)
        print("可先执行：python docker_service.py 状态")
        return code

    if code != 0:
        print("[错误] 启动失败，请确认 Docker Desktop 已启动。")
        print_last_ps_failure()
        print("可执行：python docker_service.py 状态")
        return code

    local_ok, probe_detail = wait_local_service_ready(max_wait_seconds=45, interval_seconds=1)
    if not local_ok:
        print("[警告] Docker 编排已完成，但本机接口暂不可访问。")
        print(f"最近探测结果：{probe_detail}")
        print("当前 Compose 状态：")
        show_compose_status()
        print("排查建议：")
        print("1) 先执行：python docker_service.py 状态")
        print("2) 再执行：python docker_service.py 启动 --build")
        print("3) 若仍失败，执行：powershell -NoProfile -ExecutionPolicy Bypass -File scripts\\service_control.ps1 -Action status")
        return 2

    print(f"本机健康检查：通过（{probe_detail}）")
    print_success_urls()
    return 0


def do_stop(down: bool = False) -> int:
    if down:
        print("正在彻底下线服务（删除容器与网络）...")
    else:
        print("正在临时停止服务（保留容器，便于下次快速启动）...")

    code = run_ps_action(
        "stop",
        down=down,
        progress_label="处理中",
        expected_seconds=20,
        timeout_seconds=180,
    )

    if code == 124:
        print("[错误] 停止超时，请稍后重试。")
        return code
    if code != 0:
        print("[错误] 停止失败。")
        print_last_ps_failure()
        return code

    if down:
        print("已彻底下线。")
    else:
        print("已临时停止。")
    return 0


def do_status() -> int:
    running, probe_detail = probe_local_service()
    if running:
        print("当前状态：运行中")
        print(f"本机访问地址：{LOCAL_BASE_URL}/")
        print(f"本机探测：{probe_detail}")
    else:
        hint = get_rag_runtime_hint()
        if hint == "starting":
            print("当前状态：启动中（容器已运行，接口仍在预热）")
        elif hint == "running":
            print("当前状态：容器运行中（接口暂不可访问）")
        else:
            print("当前状态：未运行（或本机不可访问）")
        print(f"本机探测：{probe_detail}")
        print("Compose 状态：")
        show_compose_status()

    url = read_public_url()
    if url:
        print(f"公网访问链接：{url}")
    else:
        print("公网访问链接：暂无")
    return 0


def interactive_menu() -> int:
    while True:
        print("\n==============================")
        print("Docker 服务控制（中文菜单）")
        print("==============================")
        print("1. 临时开启服务")
        print("2. 临时停止服务")
        print("3. 彻底下线服务")
        print("4. 查看服务状态")
        print("5. 退出")
        choice = input("请输入选项（1-5）：").strip()

        if choice == "1":
            rebuild = yes_input("是否在启动前重新构建镜像？(y=是，回车=否)：")
            code = do_start(build=rebuild)
            if code != 0:
                return code
        elif choice == "2":
            code = do_stop(down=False)
            if code != 0:
                return code
        elif choice == "3":
            confirm = yes_input("确认要彻底下线吗？(y=确认，回车=取消)：")
            if not confirm:
                print("已取消彻底下线。")
                continue
            code = do_stop(down=True)
            if code != 0:
                return code
        elif choice == "4":
            code = do_status()
            if code != 0:
                return code
        elif choice == "5":
            print("已退出。")
            return 0
        else:
            print("输入无效，请输入 1/2/3/4/5。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Docker 服务控制脚本")
    parser.add_argument(
        "action",
        nargs="?",
        choices=["启动", "临时停止", "下线", "状态", "start", "stop", "status"],
        help="可选：启动 / 临时停止 / 下线 / 状态",
    )
    parser.add_argument("--build", action="store_true", help="启动时重建镜像")
    parser.add_argument("--down", action="store_true", help="停止时使用彻底下线模式")
    return parser.parse_args()


def normalize_action(action: str | None) -> str | None:
    if action is None:
        return None
    mapping = {
        "启动": "start",
        "临时停止": "stop",
        "下线": "down",
        "状态": "status",
        "start": "start",
        "stop": "stop",
        "status": "status",
    }
    return mapping.get(action)


def yes_input(prompt: str) -> bool:
    answer = input(prompt).strip().lower()
    return answer in {"y", "yes", "是", "1"}


def is_local_service_running() -> bool:
    ok, _ = probe_local_service()
    return ok


def wait_local_service_ready(max_wait_seconds: int = 90, interval_seconds: int = 2) -> tuple[bool, str]:
    deadline = time.time() + max(0, int(max_wait_seconds))
    last = "未探测"
    while time.time() <= deadline:
        ok, detail = probe_local_service()
        last = detail
        if ok:
            return True, detail
        time.sleep(max(1, int(interval_seconds)))
    return False, last


def probe_local_service() -> tuple[bool, str]:
    probes = [
        ("/live", {200}),
        ("/", set(range(200, 500))),
    ]
    for path, accepted in probes:
        try:
            with urllib.request.urlopen(f"{LOCAL_BASE_URL}{path}", timeout=1) as resp:
                status = int(getattr(resp, "status", 0))
                detail = f"{path} -> HTTP {status}"
                if status in accepted:
                    return True, detail
                return False, detail
        except urllib.error.HTTPError as exc:
            status = int(getattr(exc, "code", 0) or 0)
            detail = f"{path} -> HTTP {status}"
            if status in accepted:
                return True, detail
            continue
        except Exception as exc:
            detail = f"{path} -> {exc.__class__.__name__}"
            continue
    return False, detail


def show_compose_status() -> None:
    code, output = run_ps_action_capture("status", timeout_seconds=90)
    if code == 0 and output.strip():
        print(output.strip())
        return
    if output.strip():
        print(output.strip())
    else:
        print("[提示] 未获取到 Compose 状态输出。")


def main() -> int:
    args = parse_args()
    action = normalize_action(args.action)

    if not action:
        return interactive_menu()
    if action == "start":
        return do_start(build=args.build)
    if action == "stop":
        return do_stop(down=False if not args.down else True)
    if action == "down":
        return do_stop(down=True)
    return do_status()


if __name__ == "__main__":
    raise SystemExit(main())
