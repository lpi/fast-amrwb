// Links the 3GPP reference (ref3gpp/build.sh) for the feature `ref3gpp`.
fn main() {
    if std::env::var_os("CARGO_FEATURE_REF3GPP").is_some() {
        println!("cargo:rerun-if-env-changed=REF3GPP_LIB");
        println!("cargo:rustc-link-search=native={}", std::env::var("REF3GPP_LIB").expect("REF3GPP_LIB: see ref3gpp/build.sh"));
        println!("cargo:rustc-link-lib=static=g3");
    }
}
