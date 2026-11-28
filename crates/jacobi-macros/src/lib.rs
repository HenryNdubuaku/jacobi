use proc_macro::{Delimiter, TokenStream, TokenTree};

/// Mark a struct as a differentiable Jacobi module.
///
/// Automatically adds `#[derive(Clone)]` (unless already derived) and implements
/// `jacobi::Module` so the struct works seamlessly with `jit`, `grad`, `value_and_grad`,
/// `vmap`, `for_loop`, optimizers, and `.safetensors` serialization.
///
/// Primitive config fields (`usize`, `f64`, `bool`, `String`, arrays/tuples of primitives)
/// are passed through automatically without needing any attribute.
#[proc_macro_attribute]
pub fn module(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let impl_ts = match expand_module(item.clone()) {
        Ok(ts) => ts,
        Err(msg) => return format!("compile_error!({:?});", msg).parse().unwrap(),
    };

    let mut out = TokenStream::new();
    if !has_derive_clone(&item) {
        let derive_clone: TokenStream = "#[derive(Clone)]".parse().unwrap();
        out.extend(derive_clone);
    }
    out.extend(item);
    out.extend(impl_ts);
    out
}

/// Derive `jacobi::Module` directly (alternative to `#[module]`).
#[proc_macro_derive(Module, attributes(module))]
pub fn derive_module(input: TokenStream) -> TokenStream {
    match expand_module(input) {
        Ok(ts) => ts,
        Err(msg) => format!("compile_error!({:?});", msg).parse().unwrap(),
    }
}

struct Field {
    name: String,
    index: usize,
    skip: bool,
    named: bool,
}

fn has_derive_clone(input: &TokenStream) -> bool {
    let tokens: Vec<TokenTree> = input.clone().into_iter().collect();
    let mut i = 0;
    while i + 1 < tokens.len() {
        if matches!(&tokens[i], TokenTree::Punct(p) if p.as_char() == '#') {
            if let TokenTree::Group(g) = &tokens[i + 1] {
                if g.delimiter() == Delimiter::Bracket {
                    let inner: Vec<TokenTree> = g.stream().into_iter().collect();
                    if matches!(inner.first(), Some(TokenTree::Ident(id)) if id.to_string() == "derive")
                    {
                        if let Some(TokenTree::Group(args)) = inner.get(1) {
                            for tt in args.stream() {
                                if let TokenTree::Ident(id) = tt {
                                    if id.to_string() == "Clone" {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i += 2;
            continue;
        }
        if let TokenTree::Ident(id) = &tokens[i] {
            if id.to_string() == "struct" {
                break;
            }
        }
        i += 1;
    }
    false
}

fn expand_module(input: TokenStream) -> Result<TokenStream, String> {
    let tokens: Vec<TokenTree> = input.into_iter().collect();
    let mut i = 0;

    while i < tokens.len() {
        if let TokenTree::Ident(id) = &tokens[i] {
            if id.to_string() == "struct" {
                i += 1;
                break;
            }
            if id.to_string() == "enum" || id.to_string() == "union" {
                return Err("#[module] only supports structs".to_string());
            }
        }
        i += 1;
    }

    let struct_name = match tokens.get(i) {
        Some(TokenTree::Ident(id)) => {
            i += 1;
            id.to_string()
        }
        _ => return Err("expected struct name".to_string()),
    };

    let mut generic_params = Vec::new();
    let mut generic_args = Vec::new();
    if matches!(tokens.get(i), Some(TokenTree::Punct(p)) if p.as_char() == '<') {
        i += 1;
        let mut depth = 1usize;
        let mut current = Vec::new();
        while i < tokens.len() && depth > 0 {
            match &tokens[i] {
                TokenTree::Punct(p) if p.as_char() == '<' => {
                    depth += 1;
                    current.push(tokens[i].clone());
                }
                TokenTree::Punct(p) if p.as_char() == '>' => {
                    depth -= 1;
                    if depth == 0 {
                        if !current.is_empty() {
                            parse_generic_param(&current, &mut generic_params, &mut generic_args);
                            current.clear();
                        }
                    } else {
                        current.push(tokens[i].clone());
                    }
                }
                TokenTree::Punct(p) if p.as_char() == ',' && depth == 1 => {
                    if !current.is_empty() {
                        parse_generic_param(&current, &mut generic_params, &mut generic_args);
                        current.clear();
                    }
                }
                _ => current.push(tokens[i].clone()),
            }
            i += 1;
        }
    }

    let mut where_tokens = Vec::new();
    if matches!(tokens.get(i), Some(TokenTree::Ident(id)) if id.to_string() == "where") {
        i += 1;
        while i < tokens.len() {
            if matches!(tokens.get(i), Some(TokenTree::Group(g)) if matches!(g.delimiter(), Delimiter::Brace | Delimiter::Parenthesis))
                || matches!(tokens.get(i), Some(TokenTree::Punct(p)) if p.as_char() == ';')
            {
                break;
            }
            where_tokens.push(tokens[i].to_string());
            i += 1;
        }
    }

    let (fields, is_tuple) = match tokens.get(i) {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
            (parse_named_fields(g.stream())?, false)
        }
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
            (parse_tuple_fields(g.stream())?, true)
        }
        Some(TokenTree::Punct(p)) if p.as_char() == ';' => (Vec::new(), false),
        _ => return Err("expected struct body".to_string()),
    };

    let impl_generics = if generic_params.is_empty() {
        String::new()
    } else {
        format!("<{}>", generic_params.join(", "))
    };
    let ty_generics = if generic_args.is_empty() {
        String::new()
    } else {
        format!("<{}>", generic_args.join(", "))
    };

    let mut where_preds: Vec<String> = Vec::new();
    if !where_tokens.is_empty() {
        where_preds.push(where_tokens.join(" "));
    }
    for arg in &generic_args {
        if !arg.starts_with('\'') {
            let is_const = generic_params
                .iter()
                .any(|p| p.trim_start().starts_with("const ") && p.contains(arg));
            if !is_const {
                where_preds.push(format!("{arg}: ::jacobi::Module"));
            }
        }
    }
    let where_clause = if where_preds.is_empty() {
        String::new()
    } else {
        format!(" where {}", where_preds.join(", "))
    };

    let mut flatten_body = String::new();
    let mut flatten_named_body = String::new();
    let mut unflatten_fields = String::new();

    for f in &fields {
        let accessor = if f.named {
            format!("self.{}", f.name)
        } else {
            format!("self.{}", f.index)
        };
        if f.skip {
            if f.named {
                unflatten_fields.push_str(&format!("{}: {}.clone(), ", f.name, accessor));
            } else {
                unflatten_fields.push_str(&format!("{}.clone(), ", accessor));
            }
        } else {
            flatten_body.push_str(&format!("::jacobi::Module::flatten(&{accessor}, out);\n"));
            let field_key = if f.named {
                f.name.clone()
            } else {
                f.index.to_string()
            };
            flatten_named_body.push_str(&format!(
                "let key = if prefix.is_empty() {{ \"{field_key}\".to_string() }} else {{ format!(\"{{prefix}}.{field_key}\") }};\n\
                 ::jacobi::Module::flatten_named(&{accessor}, &key, out);\n"
            ));
            if f.named {
                unflatten_fields.push_str(&format!(
                    "{}: ::jacobi::Module::unflatten(&{}, leaves)?, ",
                    f.name, accessor
                ));
            } else {
                unflatten_fields.push_str(&format!(
                    "::jacobi::Module::unflatten(&{}, leaves)?, ",
                    accessor
                ));
            }
        }
    }

    let construct = if fields.is_empty() && !is_tuple {
        format!("Ok({struct_name})")
    } else if is_tuple {
        format!("Ok({struct_name}({unflatten_fields}))")
    } else {
        format!("Ok({struct_name} {{ {unflatten_fields} }})")
    };

    let code = format!(
        "impl{impl_generics} ::jacobi::Module for {struct_name}{ty_generics}{where_clause} {{\n\
             fn flatten(&self, out: &mut ::std::vec::Vec<::jacobi::Tensor>) {{\n\
                 {flatten_body}\
             }}\n\
             fn flatten_named(&self, prefix: &str, out: &mut ::std::vec::Vec<(::std::string::String, ::jacobi::Tensor)>) {{\n\
                 {flatten_named_body}\
             }}\n\
             fn unflatten(&self, leaves: &mut ::std::slice::Iter<'_, ::jacobi::Tensor>) -> ::jacobi::Result<Self> {{\n\
                 {construct}\
             }}\n\
         }}"
    );

    code.parse()
        .map_err(|e| format!("failed to parse generated impl: {e}"))
}

fn parse_generic_param(toks: &[TokenTree], params: &mut Vec<String>, args: &mut Vec<String>) {
    let full = toks
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    params.push(full);

    if toks.len() >= 2 && matches!(&toks[0], TokenTree::Punct(p) if p.as_char() == '\'') {
        args.push(format!("'{}", toks[1]));
    } else if matches!(&toks[0], TokenTree::Ident(id) if id.to_string() == "const") {
        if let Some(TokenTree::Ident(name)) = toks.get(1) {
            args.push(name.to_string());
        }
    } else if let Some(TokenTree::Ident(name)) = toks.first() {
        args.push(name.to_string());
    }
}

fn has_skip_attr(attrs: &[TokenTree]) -> bool {
    let mut i = 0;
    while i + 1 < attrs.len() {
        if matches!(&attrs[i], TokenTree::Punct(p) if p.as_char() == '#') {
            if let TokenTree::Group(g) = &attrs[i + 1] {
                if g.delimiter() == Delimiter::Bracket {
                    let inner: Vec<TokenTree> = g.stream().into_iter().collect();
                    if matches!(inner.first(), Some(TokenTree::Ident(id)) if id.to_string() == "module")
                    {
                        if let Some(TokenTree::Group(args)) = inner.get(1) {
                            let text = args.stream().to_string();
                            if text.contains("skip") || text.contains("static") {
                                return true;
                            }
                        }
                    }
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    false
}

fn split_fields(stream: TokenStream) -> Vec<Vec<TokenTree>> {
    let mut fields = Vec::new();
    let mut current = Vec::new();
    let mut angle_depth = 0usize;
    for tt in stream {
        match &tt {
            TokenTree::Punct(p) if p.as_char() == '<' => {
                angle_depth += 1;
                current.push(tt);
            }
            TokenTree::Punct(p) if p.as_char() == '>' => {
                angle_depth = angle_depth.saturating_sub(1);
                current.push(tt);
            }
            TokenTree::Punct(p) if p.as_char() == ',' && angle_depth == 0 => {
                if !current.is_empty() {
                    fields.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(tt),
        }
    }
    if !current.is_empty() {
        fields.push(current);
    }
    fields
}

fn parse_named_fields(stream: TokenStream) -> Result<Vec<Field>, String> {
    let mut out = Vec::new();
    for (index, toks) in split_fields(stream).into_iter().enumerate() {
        let skip = has_skip_attr(&toks);
        let mut i = 0;
        while i < toks.len() {
            if matches!(&toks[i], TokenTree::Punct(p) if p.as_char() == '#') {
                i += 2;
                continue;
            }
            if matches!(&toks[i], TokenTree::Punct(p) if p.as_char() == ':') {
                if i > 0 {
                    if let TokenTree::Ident(name) = &toks[i - 1] {
                        out.push(Field {
                            name: name.to_string(),
                            index,
                            skip,
                            named: true,
                        });
                        break;
                    }
                }
            }
            i += 1;
        }
    }
    Ok(out)
}

fn parse_tuple_fields(stream: TokenStream) -> Result<Vec<Field>, String> {
    let mut out = Vec::new();
    for (index, toks) in split_fields(stream).into_iter().enumerate() {
        let skip = has_skip_attr(&toks);
        out.push(Field {
            name: index.to_string(),
            index,
            skip,
            named: false,
        });
    }
    Ok(out)
}
