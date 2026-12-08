use std::env;

fn main() {
    let target = env::var("TARGET").unwrap_or_else(|e| panic!("{}", e));

    if target.contains("darwin") || target.contains("ios") {
        println!("cargo:rustc-link-lib=framework=MetalKit");
    }

    if target.contains("ohos") {
        println!("cargo:rerun-if-env-changed=NAPI_BUILD_TARGET_NAME");
    }
}
