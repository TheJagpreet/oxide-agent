use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::{format_ident, quote};
use syn::{
    parse_macro_input, FnArg, ItemFn, Lit, Meta, Pat, Type,
};

// ── Type mapping ──────────────────────────────────────────────────────────────

/// Map a Rust type path to its JSON Schema type string.
fn type_to_json_schema(ty: &Type) -> &'static str {
    match ty {
        Type::Reference(r) => type_to_json_schema(&r.elem),
        Type::Path(tp) => {
            let last = tp
                .path
                .segments
                .last()
                .map(|s| s.ident.to_string())
                .unwrap_or_default();
            match last.as_str() {
                "String" | "str" => "string",
                "bool" => "boolean",
                "i8" | "i16" | "i32" | "i64" | "i128"
                | "u8" | "u16" | "u32" | "u64" | "u128"
                | "f32" | "f64" | "usize" | "isize" => "number",
                "Vec" => "array",
                _ => "string", // safe fallback
            }
        }
        _ => "string",
    }
}

/// Extract the text content of `#[doc = "..."]` attributes, joined by spaces.
fn extract_doc(attrs: &[syn::Attribute]) -> String {
    attrs
        .iter()
        .filter_map(|attr| {
            if !attr.path().is_ident("doc") {
                return None;
            }
            if let Meta::NameValue(nv) = &attr.meta {
                if let syn::Expr::Lit(expr_lit) = &nv.value {
                    if let Lit::Str(s) = &expr_lit.lit {
                        return Some(s.value().trim().to_string());
                    }
                }
            }
            None
        })
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

// ── #[ollama_tool] ────────────────────────────────────────────────────────────

/// Attribute macro that generates a companion `<fn_name>_tool_definition()`
/// function returning a typed JSON Schema definition for Ollama tool calling.
///
/// # Usage
///
/// ```rust,ignore
/// use oxide_agent_macros::ollama_tool;
///
/// /// Calculate the compound yield for an ETH staking position.
/// #[ollama_tool]
/// fn calculate_stakers_yield(
///     /// Amount of ETH to stake.
///     amount: f64,
///     /// Annual percentage yield (e.g. 4.5 for 4.5%).
///     apy: f64,
/// ) -> f64 {
///     amount * apy / 100.0
/// }
///
/// // At runtime:
/// let def = calculate_stakers_yield_tool_definition();
/// // `def` is an `oxide_agent::types::ToolDefinition` ready to send to Ollama.
/// ```
///
/// ## What gets generated
///
/// The original function is preserved unchanged.  The macro adds:
///
/// ```rust,ignore
/// pub fn calculate_stakers_yield_tool_definition() -> ::oxide_agent::types::ToolDefinition {
///     // ... JSON Schema built from the function signature and doc comments
/// }
/// ```
///
/// ## Type mapping
///
/// | Rust type | JSON Schema type |
/// |-----------|-----------------|
/// | `String`, `&str` | `"string"` |
/// | `bool` | `"boolean"` |
/// | numeric primitives | `"number"` |
/// | `Vec<T>` | `"array"` |
/// | anything else | `"string"` |
#[proc_macro_attribute]
pub fn ollama_tool(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let func = parse_macro_input!(item as ItemFn);

    let func_name = &func.sig.ident;
    let func_name_str = func_name.to_string();
    let tool_fn_name = format_ident!("{}_tool_definition", func_name);

    // Description from the function-level doc comment.
    let description = extract_doc(&func.attrs);

    // Build parameter metadata.
    struct Param {
        name: String,
        json_type: &'static str,
        description: String,
    }

    let params: Vec<Param> = func
        .sig
        .inputs
        .iter()
        .filter_map(|arg| {
            if let FnArg::Typed(pat_type) = arg {
                if let Pat::Ident(ident) = &*pat_type.pat {
                    let name = ident.ident.to_string();
                    let json_type = type_to_json_schema(&pat_type.ty);
                    let description = extract_doc(&pat_type.attrs);
                    return Some(Param { name, json_type, description });
                }
            }
            None
        })
        .collect();

    // ── Code generation ───────────────────────────────────────────────────────

    // properties map: `props.insert("amount", json!({"type":"number","description":"..."}));`
    let prop_inserts = params.iter().map(|p| {
        let name = &p.name;
        let ty = p.json_type;
        let desc = &p.description;
        if desc.is_empty() {
            quote! {
                props.insert(
                    #name.to_string(),
                    ::serde_json::json!({"type": #ty}),
                );
            }
        } else {
            quote! {
                props.insert(
                    #name.to_string(),
                    ::serde_json::json!({"type": #ty, "description": #desc}),
                );
            }
        }
    });

    // required array: all parameters are required by default.
    let required_names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();

    // Dummy span for the generated function.
    let _ = Span::call_site();

    let expanded = quote! {
        // Original function, unchanged.
        #func

        /// Auto-generated by `#[ollama_tool]`.
        pub fn #tool_fn_name() -> ::oxide_agent::types::ToolDefinition {
            let mut props = ::serde_json::Map::new();
            #(#prop_inserts)*

            ::oxide_agent::types::ToolDefinition {
                kind: "function".to_string(),
                function: ::oxide_agent::types::FunctionDefinition {
                    name: #func_name_str.to_string(),
                    description: #description.to_string(),
                    parameters: ::serde_json::json!({
                        "type": "object",
                        "properties": ::serde_json::Value::Object(props),
                        "required": [#(#required_names),*],
                    }),
                },
            }
        }
    };

    expanded.into()
}
