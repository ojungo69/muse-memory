//! Tests for `mboost::redact`. Dummy secrets are assembled at runtime so no realistic literal exists in source.

use mboost::redact::{redact_text, scan_secrets, secret_kinds};

fn gh_token() -> String {
    format!("{}{}{}", "gh", "p_", "A1".repeat(18))
}
fn gh_pat() -> String {
    format!("{}{}{}", "github", "_pat_", "a1B2".repeat(6))
}
fn anthropic() -> String {
    format!("{}{}{}", "sk", "-ant-", "ab12".repeat(6))
}
fn openai_proj() -> String {
    format!("{}{}{}", "sk", "-proj-", "Zy9x".repeat(6))
}
fn openai_plain() -> String {
    format!("{}{}", "sk-", "Qw3rTy9uIo1pAs2dFg4hJk5l")
}
fn aws() -> String {
    format!("{}{}{}", "AKI", "A", "ABCD1234ABCD1234")
}
fn aws_sts() -> String {
    format!("{}{}{}", "ASI", "A", "ZXCV9876ZXCV9876")
}
fn slack() -> String {
    format!("{}{}{}", "xox", "b-", "1234567890-abcdefghij")
}
fn google() -> String {
    format!("{}{}{}", "AI", "za", "Ab1".repeat(11) + "Zz")
}
fn pem() -> String {
    format!("{}{}{}", "-----BEGIN ", "RSA PRIVATE KEY", "-----")
}
fn url_creds() -> String {
    format!(
        "postgres://{}:{}@db.internal:5432/app",
        "admin", "s3cr3tPw0rd"
    )
}
fn jwt() -> String {
    format!(
        "{}{}.{}{}.{}",
        "eyJ", "hbGciOiJIUzI1", "eyJ", "zdWIiOiIxMjM0NTY3", "abcdefghijKLMNop"
    )
}
fn bearer_tok() -> String {
    "abcd1234efgh5678ijkl9012".to_string()
}

fn one(text: &str) -> mboost::redact::SecretFinding {
    let f = scan_secrets(text);
    assert_eq!(f.len(), 1, "expected exactly one finding in {f:?}");
    f.into_iter().next().unwrap()
}

#[test]
fn detects_every_pattern_with_masked_preview() {
    let cases: Vec<(String, &str, &str)> = vec![
        (gh_token(), "github_token", "ghp_****"),
        (gh_pat(), "github_pat", "gith****"),
        (anthropic(), "anthropic_key", "sk-a****"),
        (openai_proj(), "openai_key", "sk-****"),
        (openai_plain(), "openai_key", "sk-****"),
        (aws(), "aws_access_key_id", "AKIA****"),
        (aws_sts(), "aws_access_key_id", "ASIA****"),
        (slack(), "slack_token", "xoxb****"),
        (google(), "google_api_key", "AIza****"),
        (pem(), "private_key", "----****"),
        (url_creds(), "url_credentials", "postgres://****"),
        (jwt(), "jwt", "eyJ****"),
        (
            format!("Authorization: Bearer {}", bearer_tok()),
            "bearer_token",
            "Bearer ****",
        ),
    ];
    for (secret, kind, preview) in cases {
        let text = format!("note: {secret} end");
        let f = one(&text);
        assert_eq!(f.kind, kind, "{kind}");
        assert_eq!(f.preview, preview, "{kind}");
        assert!(!f.preview.contains(&secret), "{kind}");
        let (red, n) = redact_text(&text);
        assert_eq!(n, 1, "{kind}");
        assert!(red.contains(&format!("[REDACTED:{kind}]")), "{kind}: {red}");
        assert!(!red.contains(&secret), "{kind}");
        assert!(red.starts_with("note: ") || red.starts_with("note:"));
    }
}

#[test]
fn every_declared_kind_is_exercised() {
    let kinds = secret_kinds();
    for k in [
        "github_token",
        "github_pat",
        "anthropic_key",
        "openai_key",
        "aws_access_key_id",
        "slack_token",
        "google_api_key",
        "private_key",
        "url_credentials",
        "jwt",
        "bearer_token",
    ] {
        assert!(kinds.contains(&k), "{k}");
    }
}

#[test]
fn all_github_prefixes_match() {
    for p in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"] {
        let s = format!("{p}{}", "B2".repeat(18));
        assert_eq!(one(&s).kind, "github_token", "{p}");
    }
}

#[test]
fn pem_variants() {
    for label in [
        "PRIVATE KEY",
        "RSA PRIVATE KEY",
        "EC PRIVATE KEY",
        "OPENSSH PRIVATE KEY",
        "ENCRYPTED PRIVATE KEY",
    ] {
        let s = format!("-----BEGIN {label}-----\nMIIE...\n-----END {label}-----");
        assert_eq!(one(&s).kind, "private_key", "{label}");
    }
    assert!(scan_secrets("-----BEGIN PUBLIC KEY-----").is_empty());
    assert!(scan_secrets("-----BEGIN CERTIFICATE-----").is_empty());
}

#[test]
fn positions_are_one_based_chars() {
    let t = gh_token();
    let text = format!("first line\nあいう {t}\nthird");
    let f = one(&text);
    assert_eq!((f.line, f.col), (2, 5));
    let f2 = one(&t);
    assert_eq!((f2.line, f2.col), (1, 1));
}

#[test]
fn multiple_findings_are_ordered_and_counted() {
    let text = format!(
        "{}\nmid {}\n{} and {}",
        aws(),
        gh_token(),
        slack(),
        anthropic()
    );
    let f = scan_secrets(&text);
    let kinds: Vec<&str> = f.iter().map(|x| x.kind.as_str()).collect();
    assert_eq!(
        kinds,
        [
            "aws_access_key_id",
            "github_token",
            "slack_token",
            "anthropic_key"
        ]
    );
    assert!(
        f.windows(2)
            .all(|w| (w[0].line, w[0].col) < (w[1].line, w[1].col))
    );
    let (red, n) = redact_text(&text);
    assert_eq!(n, 4);
    assert!(
        scan_secrets(&red).is_empty(),
        "redaction must be idempotent: {red}"
    );
}

#[test]
fn anthropic_wins_over_openai_overlap() {
    let f = one(&anthropic());
    assert_eq!(f.kind, "anthropic_key");
}

#[test]
fn no_false_positives_on_prose_and_near_misses() {
    let negatives = [
        "ghp_tooshort",
        "ghx_AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "task-abcdefghijklmnopqrstuvwxyz",
        "risk-assessment-for-the-quarterly-plan-2026",
        "sk-short",
        "AKIA123",
        "xoxb-short",
        "AIza-short",
        "Bearer authentication is described in the docs for everyone",
        "the Bearer scheme abcdefghijklmnopqrstuvwxyz has no digits",
        "https://example.com/path?x=1",
        "https://user@example.com/",
        "postgres://admin:password@localhost/db",
        "postgres://user:<password>@localhost/db",
        "postgres://user:${DB_PASS}@localhost/db",
        "postgres://user:****@localhost/db",
        "eyJhbGciOi.notajwt",
        "just a normal memory note: 今後は丁寧に説明する",
    ];
    for n in negatives {
        assert!(
            scan_secrets(n).is_empty(),
            "false positive on {n:?}: {:?}",
            scan_secrets(n)
        );
        assert_eq!(redact_text(n), (n.to_string(), 0));
    }
    let example = format!("{}{}{}", "AKI", "A", "IOSFODNN7EXAMPLE");
    assert!(scan_secrets(&example).is_empty());
}

#[test]
fn raw_secrets_never_leak_via_debug_or_json() {
    let secrets = [gh_token(), anthropic(), url_creds(), jwt(), aws(), google()];
    let text = secrets.join("\n");
    let findings = scan_secrets(&text);
    assert_eq!(findings.len(), secrets.len());
    let dbg = format!("{findings:?}");
    let json = serde_json::to_string(&findings).unwrap();
    for s in &secrets {
        assert!(!dbg.contains(s.as_str()) && !json.contains(s.as_str()));
    }
    assert!(!json.contains("s3cr3tPw0rd") && !json.contains("admin"));
    for f in &findings {
        assert!(f.preview.ends_with("****"));
        assert!(f.preview.chars().count() <= 15);
    }
}

#[test]
fn empty_and_unicode_input() {
    assert!(scan_secrets("").is_empty());
    assert_eq!(redact_text(""), (String::new(), 0));
    let s = format!("日本語🙂{}終わり", gh_token());
    let (red, n) = redact_text(&s);
    assert_eq!(
        (red.as_str(), n),
        ("日本語🙂[REDACTED:github_token]終わり", 1)
    );
}

#[test]
fn redacts_complete_pem_private_key_block_without_swallowing_following_text() {
    let hdr = format!("{}BEGIN RSA PRIVATE KEY{}", "-----", "-----");
    let end = format!("{}END RSA PRIVATE KEY{}", "-----", "-----");
    let body = "MIIEowIBAAKCAQEA_FAKE_BODY_LINE";
    let text = format!("before\n{hdr}\n{body}\n{end}\nafter\n{hdr}\nunclosed");
    let (red, n) = redact_text(&text);
    assert_eq!(n, 2);
    assert!(!red.contains(body), "PEM body leaked: {red}");
    assert!(!red.contains(&end), "PEM end leaked: {red}");
    assert!(
        red.contains("before\n[REDACTED:private_key]\nafter\n[REDACTED:private_key]\nunclosed")
    );
}
