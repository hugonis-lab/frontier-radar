"""Tests for network safety, URL sanitization, VRAM estimation, and hardware tiering."""

from __future__ import annotations

import ipaddress
import tempfile
import unittest
from pathlib import Path

from frontier_radar.config import default_hardware_tiers, load_settings
from frontier_radar.net import (
    NetworkSafetyError,
    check_outbound_hygiene,
    is_loopback_host,
    is_public_global_ip,
    sanitize_public_url,
    validate_loopback_url,
    validate_public_url,
)
from frontier_radar.vram import classify_hardware_tiers, estimate_model_vram_gb, max_supported_vram_gb


class NetSafetyTests(unittest.TestCase):
    def test_public_global_ip_blocks_private_loopback_and_cgnat(self) -> None:
        self.assertTrue(is_public_global_ip("1.1.1.1"))
        self.assertTrue(is_public_global_ip("93.184.216.34"))
        self.assertFalse(is_public_global_ip("127.0.0.1"))
        self.assertFalse(is_public_global_ip("::1"))
        rfc1918_a = str(ipaddress.IPv4Address((10 << 24) | 1))
        rfc1918_c = str(ipaddress.IPv4Address((192 << 24) | (168 << 16) | 1))
        cgnat_ip = str(ipaddress.IPv4Address((100 << 24) | (64 << 16) | 5))
        tailnet_v6 = str(ipaddress.IPv6Address((0xFD7A115CA1E0 << 80) | 1))
        self.assertFalse(is_public_global_ip(rfc1918_a))
        self.assertFalse(is_public_global_ip(rfc1918_c))
        self.assertFalse(is_public_global_ip(cgnat_ip))
        self.assertFalse(is_public_global_ip(tailnet_v6))

    def test_sanitize_public_url_drops_malformed_and_strips_tracking(self) -> None:
        self.assertIsNone(sanitize_public_url("http:///go/v1/broken-redirect"))
        self.assertIsNone(sanitize_public_url("javascript:alert(1)"))
        self.assertIsNone(sanitize_public_url("http://127.0.0.1:8880/search"))
        self.assertIsNone(sanitize_public_url("https://host.local/api"))
        self.assertIsNone(sanitize_public_url("https://user:pass@example.com/a"))
        cleaned = sanitize_public_url("https://Example.COM/path?utm_source=x&id=42&fbclid=abc#frag")
        self.assertEqual(cleaned, "https://example.com/path?id=42")

    def test_validate_public_url_rejects_private_dns_resolution(self) -> None:
        priv = str(ipaddress.IPv4Address((10 << 24) | 2))
        with self.assertRaises(NetworkSafetyError):
            validate_public_url("https://example.com/test", resolver=lambda _h, _p: [priv])
        parsed, ip, port = validate_public_url("https://example.com/test", resolver=lambda _h, _p: ["93.184.216.34"])
        self.assertEqual(parsed.hostname, "example.com")
        self.assertEqual(ip, "93.184.216.34")
        self.assertEqual(port, 443)

    def test_validate_loopback_url_enforces_loopback_only(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1"))
        self.assertTrue(is_loopback_host("localhost"))
        parsed = validate_loopback_url("http://127.0.0.1:8880/search")
        self.assertEqual(parsed.port, 8880)
        with self.assertRaises(NetworkSafetyError):
            validate_loopback_url("https://example.com/search")

    def test_outbound_hygiene_blocks_secrets_and_home_paths(self) -> None:
        fake_aws = "AKIA" + "1234567890ABCDEF"
        self.assertIsNotNone(check_outbound_hygiene(f"search {fake_aws}"))
        self.assertIsNotNone(check_outbound_hygiene("file /home/alice/notes.md"))
        self.assertIsNone(check_outbound_hygiene("vLLM FP4 quantization benchmark"))


class VramAndConfigTests(unittest.TestCase):
    def test_safetensors_vram_estimation_and_tier_classification(self) -> None:
        tiers = default_hardware_tiers()
        # 26.4B mixed precision (BF16 + F8 + packed U8 NVFP4)
        st = {
            "parameters": {
                "F32": 250_000,
                "BF16": 1_900_000_000,
                "F8_E4M3": 4_000_000_000,
                "U8": 20_400_000_000,
            },
            "total": 26_300_250_000,
        }
        vram_gb, src = estimate_model_vram_gb("org/Model-26B-NVFP4", tags=["nvfp4"], safetensors=st)
        self.assertEqual(src, "safetensors")
        self.assertIsNotNone(vram_gb)
        assert vram_gb is not None
        self.assertGreater(vram_gb, 16.0)
        self.assertLess(vram_gb, 24.0)
        matched = classify_hardware_tiers(vram_gb, tiers)
        self.assertIn("tier_24gb", matched)
        self.assertNotIn("tier_16gb", matched)

    def test_name_heuristic_classifies_16gb_and_oversized_models(self) -> None:
        tiers = default_hardware_tiers()
        vram_14b_awq, src = estimate_model_vram_gb("org/Coder-14B-AWQ", tags=["awq"])
        self.assertEqual(src, "name_quant_heuristic")
        assert vram_14b_awq is not None
        self.assertLess(vram_14b_awq, 16.0)
        matched = classify_hardware_tiers(vram_14b_awq, tiers)
        self.assertIn("tier_16gb", matched)
        self.assertIn("tier_24gb", matched)

        vram_70b_q4, _ = estimate_model_vram_gb("org/Big-70B-Q4_K_M-GGUF", tags=["gguf"])
        assert vram_70b_q4 is not None
        self.assertGreater(vram_70b_q4, 24.0)
        self.assertLess(vram_70b_q4, 48.0)
        self.assertEqual(classify_hardware_tiers(vram_70b_q4, tiers), ["tier_24gb:dual"])
        self.assertEqual(max_supported_vram_gb(tiers), 48.0)

    def test_vram_estimation_covers_safetensors_total_gguf_moe_and_fallbacks(self) -> None:
        from frontier_radar.models import HardwareTier

        # Invalid/zero parameters ignored; packed I32 4-bit uses 4 bytes per element.
        st_i32 = {
            "parameters": {"BAD": "not-a-number", "F16": 0, "I32": 1_000_000_000},
        }
        vram_i32, src_i32 = estimate_model_vram_gb("org/Model-GPTQ-4bit", safetensors=st_i32)
        self.assertEqual(src_i32, "safetensors")
        self.assertIsNotNone(vram_i32)

        # Fallback to safetensors.total when parameters dict is absent or empty.
        vram_st_total, src_st_total = estimate_model_vram_gb(
            "org/Model-Plain",
            safetensors={"parameters": {}, "total": 8_000_000_000},
        )
        self.assertEqual(src_st_total, "safetensors_total")
        assert vram_st_total is not None
        self.assertGreater(vram_st_total, 14.0)

        # Non-numeric safetensors.total falls through cleanly to gguf metadata.
        vram_gguf, src_gguf = estimate_model_vram_gb(
            "org/Model-GGUF",
            tags=["gguf"],
            safetensors={"total": "invalid"},
            gguf={"total": 7_000_000_000},
        )
        self.assertEqual(src_gguf, "gguf")
        assert vram_gguf is not None
        self.assertLess(vram_gguf, 6.0)

        # Invalid gguf total falls through to MoE name heuristic.
        vram_moe, src_moe = estimate_model_vram_gb(
            "org/Mixtral-8x7B-Q4_K_M",
            gguf={"total": "oops"},
        )
        self.assertEqual(src_moe, "name_quant_heuristic")
        assert vram_moe is not None
        self.assertGreater(vram_moe, 25.0)

        # Dense name without quant uses bf16 heuristic; missing/tiny param names return None.
        vram_bf16, src_bf16 = estimate_model_vram_gb("org/Dense-8B")
        self.assertEqual(src_bf16, "name_bf16_heuristic")
        assert vram_bf16 is not None
        self.assertGreater(vram_bf16, 14.0)

        self.assertEqual(estimate_model_vram_gb("org/NoParamCount"), (None, ""))
        self.assertEqual(estimate_model_vram_gb("org/Micro-0.1B"), (None, ""))

        # Hardware tier edge cases: None/zero VRAM, empty tier list, single-only tier.
        self.assertEqual(classify_hardware_tiers(None, default_hardware_tiers()), [])
        self.assertEqual(classify_hardware_tiers(0.0, default_hardware_tiers()), [])
        self.assertEqual(max_supported_vram_gb([]), 48.0)
        single_tier = [HardwareTier(id="solo", label="Solo", max_vram_gb=12.0, dual_max_vram_gb=None)]
        self.assertEqual(max_supported_vram_gb(single_tier), 12.0)

    def test_load_settings_respects_env_and_local_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "config.json"
            cfg.write_text(
                '{"high_roi_threshold": 82, "days_back": 7, "hardware_tiers": [{"id": "small", "label": "12GB", "max_vram_gb": 12}]}',
                encoding="utf-8",
            )
            env = {
                "HOME": str(root),
                "XDG_STATE_HOME": str(root / "state"),
                "FRONTIER_RADAR_SEARCH_URL": "off",
                "FRONTIER_RADAR_DAYS_BACK": "10",
            }
            s = load_settings(config_path=cfg, env=env)
            self.assertIsNone(s.search_url)
            self.assertEqual(s.days_back, 10)  # env overrides local config
            self.assertEqual(s.high_roi_threshold, 82.0)
            self.assertEqual(len(s.hardware_tiers), 1)
            self.assertEqual(s.hardware_tiers[0].id, "small")


if __name__ == "__main__":
    unittest.main()
