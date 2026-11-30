use std::fs;

use jacobi::io;
use jacobi::prelude::*;

fn init_cpu() {
    use_backend(Backend::Cpu).expect("CPU PJRT plugin required");
}

#[test]
fn safetensors_module_roundtrip() -> Result<()> {
    init_cpu();
    set_seed(7);

    #[module]
    struct Model {
        l1: Linear,
        l2: Linear,
    }

    let m = Model {
        l1: Linear::new(3, 4),
        l2: Linear::new(4, 2),
    };

    let path = std::env::temp_dir().join("jacobi_test_model.safetensors");
    m.save(&path)?;

    let map = io::safetensors::load_map(&path)?;
    assert!(map.contains_key("l1.w"));
    assert!(map.contains_key("l1.b"));
    assert!(map.contains_key("l2.w"));
    assert!(map.contains_key("l2.b"));

    let reloaded = m.load(&path)?;
    assert_eq!(m.l1.w.to_vec_f32()?, reloaded.l1.w.to_vec_f32()?);
    assert_eq!(m.l2.b.to_vec_f32()?, reloaded.l2.b.to_vec_f32()?);

    let mapped = io::mmap::MmapFile::open(&path)?;
    assert!(!mapped.is_empty());
    let from_mmap = io::safetensors::load_bytes(&mapped)?;
    assert_eq!(from_mmap["l1.w"].to_vec_f32()?, m.l1.w.to_vec_f32()?);
    let _ = fs::remove_file(&path);
    Ok(())
}

#[test]
fn npy_and_csv_roundtrip() -> Result<()> {
    init_cpu();
    let t = Tensor::from_f32(&[1.5, 2.5, 3.5, 4.5], &[2, 2]);
    let npy_path = std::env::temp_dir().join("jacobi_test.npy");
    io::npy::save_npy(&t, &npy_path)?;
    let loaded = io::npy::load_npy(&npy_path)?;
    assert_eq!(loaded.shape(), vec![2, 2]);
    assert_eq!(loaded.to_vec_f32()?, vec![1.5, 2.5, 3.5, 4.5]);
    let _ = fs::remove_file(&npy_path);

    let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
    let y = Tensor::from_f32(&[4.0, 5.0, 6.0], &[3]);
    let csv_path = std::env::temp_dir().join("jacobi_test.csv");
    io::table::save_csv(&[("x", &x), ("y", &y)], &csv_path)?;
    let cols = io::table::load_csv(&csv_path)?;
    assert_eq!(cols["x"].to_vec_f32()?, vec![1.0, 2.0, 3.0]);
    assert_eq!(cols["y"].to_vec_f32()?, vec![4.0, 5.0, 6.0]);
    let _ = fs::remove_file(&csv_path);
    Ok(())
}

#[test]
fn png_and_wav_fixtures_and_roundtrip() -> Result<()> {
    init_cpu();
    for fixture in ["gradient.png", "gray.png", "filtered.png", "pal.png"] {
        let img = io::image::load_png(format!("tests/fixtures/{}", fixture))?;
        assert!(img.ndim() == 2 || img.ndim() == 3);
    }

    let img = io::image::load_png("tests/fixtures/gradient.png")?;
    let out_png = std::env::temp_dir().join("jacobi_test_rt.png");
    io::image::save_png(&img, &out_png)?;
    let img2 = io::image::load_png(&out_png)?;
    assert_eq!(img.shape(), img2.shape());
    let _ = fs::remove_file(&out_png);

    for fixture in ["mono16.wav", "mono24.wav", "stereo8.wav"] {
        let clip = io::audio::load_wav(format!("tests/fixtures/{}", fixture))?;
        assert!(clip.sample_rate > 0);
        assert!(!clip.samples.shape().is_empty());
    }
    let clip = io::audio::load_wav("tests/fixtures/mono16.wav")?;
    let out_wav = std::env::temp_dir().join("jacobi_test_rt.wav");
    io::audio::save_wav(&clip.samples, clip.sample_rate, &out_wav)?;
    let clip2 = io::audio::load_wav(&out_wav)?;
    assert_eq!(clip.sample_rate, clip2.sample_rate);
    assert_eq!(clip.samples.shape(), clip2.samples.shape());
    let _ = fs::remove_file(&out_wav);
    Ok(())
}

#[test]
fn hf_tokenizer_sharded_safetensors_plot_and_mlir_export() -> Result<()> {
    init_cpu();

    #[cfg(feature = "hf")]
    {
        let tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "Ġ": 2, "aa": 3, "aab": 4, "Ġaab": 5},
                "merges": ["a a", "aa b", "Ġ aab"]
            }
        }"#;
        let tok = Tokenizer::from_bytes(tok_json.as_bytes())?;
        assert_eq!(tok.vocab_size(), 6);
        let ids = tok.encode("aab aab")?;
        assert_eq!(ids, vec![4, 5]);
        assert_eq!(tok.decode(&ids)?, "aab aab");
        let t_ids = tok.encode_tensor("aab aab")?;
        assert_eq!(tok.decode_tensor(&t_ids)?, "aab aab");
    }

    let dir = std::env::temp_dir().join("jacobi_sharded_test");
    let _ = fs::create_dir_all(&dir);
    let mut shard1 = std::collections::BTreeMap::new();
    shard1.insert("w1".to_string(), Tensor::from_f32(&[1.0, 2.0], &[2]));
    let mut shard2 = std::collections::BTreeMap::new();
    shard2.insert("w2".to_string(), Tensor::from_f32(&[3.0, 4.0], &[2]));
    io::safetensors::save(&shard1, dir.join("model-00001-of-00002.safetensors"))?;
    io::safetensors::save(&shard2, dir.join("model-00002-of-00002.safetensors"))?;
    let index_path = dir.join("model.safetensors.index.json");
    fs::write(
        &index_path,
        r#"{"weight_map": {"w1": "model-00001-of-00002.safetensors", "w2": "model-00002-of-00002.safetensors"}}"#,
    )?;
    let loaded = io::safetensors::load_sharded(&index_path)?;
    assert_eq!(loaded["w1"].to_vec_f32()?, vec![1.0, 2.0]);
    assert_eq!(loaded["w2"].to_vec_f32()?, vec![3.0, 4.0]);
    let _ = fs::remove_dir_all(&dir);

    let x = Tensor::linspace(0.0, std::f64::consts::TAU, 16);
    let y = x.sin();
    let svg = io::plot::Figure::new()
        .title("sin(x)")
        .xlabel("x")
        .ylabel("y")
        .plot(&x, &y, Some("sin"))?
        .render_svg()?;
    assert!(svg.contains("<svg") && svg.contains("sin(x)"));

    let layer = Linear::new(4, 2);
    let sample_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let expected = eval(|| layer.forward(&sample_in))?.to_vec_f32()?;
    let mlir = io::export::trace_export_mlir(&layer, &sample_in, |l, x| l.forward(&x))?;
    let eng = jacobi::default_engine()?;
    let exec = eng.compile(&mlir)?;
    let out = eng.run_host(&exec, &[sample_in.to_host()?])?;
    let actual = out[0].to_vec_f32();
    for (a, b) in expected.iter().zip(&actual) {
        assert!((a - b).abs() < 1e-5, "{} vs {}", a, b);
    }
    Ok(())
}

#[test]
fn onnx_export_mlp_cnn_and_transformer() -> Result<()> {
    init_cpu();
    manual_seed(42);

    #[module]
    struct Mlp {
        l1: Linear,
        ln: LayerNorm,
        l2: Linear,
    }
    impl Mlp {
        fn forward(&self, x: &Tensor) -> Tensor {
            self.l2
                .forward(&self.ln.forward(&self.l1.forward(x)).gelu())
        }
    }
    let mlp = Mlp {
        l1: Linear::new(4, 8),
        ln: LayerNorm::new(8),
        l2: Linear::new(8, 2),
    };
    let mlp_in = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0], &[1, 4]);
    let mlp_expected = eval(|| mlp.forward(&mlp_in))?;
    let mlp_path = std::env::temp_dir().join("jacobi_test_mlp.onnx");
    mlp.export_onnx(&mlp_in, |m, x| m.forward(&x), &mlp_path)?;
    let mlp_bytes = fs::read(&mlp_path)?;
    assert!(mlp_bytes.len() > 100);
    assert!(mlp_bytes.windows(6).any(|w| w == b"jacobi"));
    assert!(mlp_bytes.windows(4).any(|w| w == b"l1.w"));
    let _ = fs::remove_file(&mlp_path);

    #[module]
    struct Cnn {
        c1: Conv2d,
        head: Linear,
    }
    impl Cnn {
        fn forward(&self, x: &Tensor) -> Tensor {
            let h = self.c1.forward(x).relu();
            let p1 = h.max_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]);
            let p2 = h.avg_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]);
            let p = (&p1 + &p2).pad(&[(0, 0), (1, 1), (1, 1), (0, 0)], 0.0);
            let g = p.mean_axes(&[1, 2]);
            self.head.forward(&g)
        }
    }
    let cnn = Cnn {
        c1: Conv2d::new(1, 4, 3).stride(1).padding(1),
        head: Linear::new(4, 2),
    };
    let cnn_in = Tensor::randn(&[1, 8, 8, 1]);
    let cnn_expected = eval(|| cnn.forward(&cnn_in))?;
    let cnn_bytes = io::onnx::trace_export_onnx(&cnn, &cnn_in, |m, x| m.forward(&x))?;
    assert!(cnn_bytes.windows(4).any(|w| w == b"Conv"));
    assert!(cnn_bytes.windows(7).any(|w| w == b"MaxPool"));
    assert!(cnn_bytes.windows(11).any(|w| w == b"AveragePool"));

    #[module]
    struct MiniAttn {
        emb: Embedding,
        qkv: Linear,
        out: Linear,
    }
    impl MiniAttn {
        fn forward(&self, ids: &Tensor) -> Tensor {
            let x = self.emb.forward(ids);
            let q = x.matmul(&self.qkv.w).reshape(&[1, 4, 8]);
            let mask = nn::causal_mask(4);
            let attn = nn::scaled_dot_product_attention(&q, &q, &q, Some(&mask)).reshape(&[4, 8]);
            let first = attn.slice_axis(0, 0, 2).reverse(&[0]);
            let second = attn.slice_axis(0, 2, 4);
            let joined = Tensor::concat(&[&first, &second], 0);
            self.out.forward(&joined)
        }
    }
    let attn = MiniAttn {
        emb: Embedding::new(16, 8),
        qkv: Linear::new(8, 8),
        out: Linear::new(8, 16),
    };
    let ids = Tensor::from_i32(&[1, 2, 3, 4], &[4]);
    let attn_expected = eval(|| attn.forward(&ids))?;
    let attn_bytes = io::onnx::trace_export_onnx(&attn, &ids, |m, x| m.forward(&x))?;
    assert!(attn_bytes.windows(6).any(|w| w == b"Gather"));
    assert!(attn_bytes.windows(6).any(|w| w == b"MatMul"));

    if let Ok(dir) = std::env::var("JACOBI_ONNX_DUMP_DIR") {
        let dir = std::path::Path::new(&dir);
        fs::create_dir_all(dir)?;
        fs::write(dir.join("mlp.onnx"), &mlp_bytes)?;
        io::npy::save_npy(&mlp_in, dir.join("mlp_in.npy"))?;
        io::npy::save_npy(&mlp_expected, dir.join("mlp_out.npy"))?;
        fs::write(dir.join("cnn.onnx"), &cnn_bytes)?;
        io::npy::save_npy(&cnn_in, dir.join("cnn_in.npy"))?;
        io::npy::save_npy(&cnn_expected, dir.join("cnn_out.npy"))?;
        fs::write(dir.join("attn.onnx"), &attn_bytes)?;
        io::npy::save_npy(&ids, dir.join("attn_in.npy"))?;
        io::npy::save_npy(&attn_expected, dir.join("attn_out.npy"))?;
    }
    Ok(())
}

fn pb_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn pb_bytes_field(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_varint(buf, ((field as u64) << 3) | 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn pb_piece(piece: &str, score: f32, kind: u64) -> Vec<u8> {
    let mut b = Vec::new();
    pb_bytes_field(&mut b, 1, piece.as_bytes());
    pb_varint(&mut b, (2 << 3) | 5);
    b.extend_from_slice(&score.to_le_bytes());
    pb_varint(&mut b, 3 << 3);
    pb_varint(&mut b, kind);
    b
}

#[test]
fn i16_bf16_f16_safetensors_metadata_and_sentencepiece() -> Result<()> {
    init_cpu();

    let pcm = Tensor::from_i16(&[-32768, -100, 0, 1234, 32767], &[5]);
    assert_eq!(pcm.dtype(), Dtype::I16);
    assert_eq!(pcm.to_host()?.as_i16()?, &[-32768, -100, 0, 1234, 32767]);
    let wav_i16 = io::audio::load_wav_i16("tests/fixtures/mono16.wav")?;
    assert_eq!(wav_i16.samples.dtype(), Dtype::I16);
    assert!(wav_i16.samples.numel() > 0);
    let npy_i16 = std::env::temp_dir().join("jacobi_test_i16.npy");
    io::npy::save_npy(&pcm, &npy_i16)?;
    let pcm_rt = io::npy::load_npy(&npy_i16)?;
    assert_eq!(pcm_rt.dtype(), Dtype::I16);
    assert_eq!(pcm_rt.to_host()?.as_i16()?, &[-32768, -100, 0, 1234, 32767]);
    let _ = fs::remove_file(&npy_i16);

    let mut ckpt = std::collections::BTreeMap::new();
    ckpt.insert(
        "w_bf16".to_string(),
        Tensor::from_f32(&[1.0, -2.5, 3.25], &[3]).to_bf16(),
    );
    ckpt.insert(
        "w_f16".to_string(),
        Tensor::from_f32(&[0.5, -1.5, 4.0], &[3]).to_f16(),
    );
    ckpt.insert("pcm_i16".to_string(), pcm.clone());
    let mut meta = std::collections::HashMap::new();
    meta.insert("step".to_string(), "1024".to_string());
    meta.insert("format".to_string(), "jacobi".to_string());
    let st_path = std::env::temp_dir().join("jacobi_test_bf16_meta.safetensors");
    io::safetensors::save_with_metadata(&ckpt, meta, &st_path)?;

    let read_meta = io::safetensors::read_metadata(&st_path)?;
    assert_eq!(read_meta.get("step").map(String::as_str), Some("1024"));
    assert_eq!(read_meta.get("format").map(String::as_str), Some("jacobi"));

    let reloaded = io::safetensors::load_map(&st_path)?;
    assert_eq!(reloaded["w_bf16"].dtype(), Dtype::BF16);
    assert_eq!(reloaded["w_f16"].dtype(), Dtype::F16);
    assert_eq!(reloaded["pcm_i16"].dtype(), Dtype::I16);
    assert_eq!(reloaded["w_bf16"].to_vec_f32()?, vec![1.0, -2.5, 3.25]);
    assert_eq!(reloaded["w_f16"].to_vec_f32()?, vec![0.5, -1.5, 4.0]);
    assert_eq!(
        reloaded["pcm_i16"].to_host()?.as_i16()?,
        &[-32768, -100, 0, 1234, 32767]
    );
    let _ = fs::remove_file(&st_path);

    let mut model_bytes = Vec::new();
    for (piece, score, kind) in [
        ("<unk>", 0.0, 2),
        ("<s>", 0.0, 3),
        ("</s>", 0.0, 3),
        ("\u{2581}hello", -1.0, 1),
        ("\u{2581}world", -1.0, 1),
        ("\u{2581}", -5.0, 1),
        ("h", -4.0, 1),
        ("e", -4.0, 1),
        ("l", -4.0, 1),
        ("o", -4.0, 1),
        ("<0x21>", 0.0, 6),
    ] {
        let p = pb_piece(piece, score, kind);
        pb_bytes_field(&mut model_bytes, 1, &p);
    }
    let sp = SentencePiece::from_bytes(&model_bytes)?;
    assert_eq!(sp.vocab_size(), 11);
    assert_eq!(sp.bos_id(), Some(1));
    assert_eq!(sp.eos_id(), Some(2));
    let text = "hello world!";
    let tok_offsets = sp.encode_with_offsets(text);
    assert_eq!(tok_offsets, vec![(3, 0, 5), (4, 5, 11), (10, 11, 12)]);
    assert_eq!(&text[tok_offsets[0].1..tok_offsets[0].2], "hello");
    assert_eq!(&text[tok_offsets[1].1..tok_offsets[1].2], " world");
    assert_eq!(&text[tok_offsets[2].1..tok_offsets[2].2], "!");
    let ids: Vec<u32> = tok_offsets.iter().map(|&(id, _, _)| id).collect();
    assert_eq!(sp.decode(&ids), "hello world!");
    let sp_tensor = sp.encode_tensor(text)?;
    assert_eq!(sp.decode_tensor(&sp_tensor)?, "hello world!");

    let lin = Linear::new(4, 3).to_bf16();
    let sample = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0], &[1, 4]);
    let expected = eval(|| lin.forward(&sample.to_bf16()).to_f32())?.to_vec_f32()?;
    let ext_mlir = std::env::temp_dir().join("jacobi_ext_test.mlir");
    let ext_st = std::env::temp_dir().join("jacobi_ext_test.safetensors");
    io::export::export_mlir_with_weights(
        &lin,
        &sample,
        |m, x| m.forward(&x.to_bf16()).to_f32(),
        &ext_mlir,
        &ext_st,
    )?;
    let runner = io::serve::MlirRunner::load_with_weights(&ext_mlir, &ext_st)?;
    let out = runner.run(&[sample.to_host()?])?;
    for (a, b) in expected.iter().zip(out[0].to_vec_f32()) {
        assert!((a - b).abs() < 1e-4, "{} vs {}", a, b);
    }
    let _ = fs::remove_file(&ext_mlir);
    let _ = fs::remove_file(&ext_st);
    Ok(())
}

#[test]
fn dlpack_zero_copy_and_strided_roundtrip() {
    use jacobi::io::dlpack::{
        DLDataType, DLDevice, DLManagedTensor, DLTensor, K_DL_CPU, K_DL_FLOAT,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");

    let t_f32 = Tensor::from_f32(&[1.25, -2.5, 3.75, 4.0, 5.5, -6.25], &[2, 3]);
    let cap = t_f32.to_dlpack().expect("to_dlpack f32");
    assert_eq!(cap.device().device_type, K_DL_CPU);
    assert_eq!(cap.shape(), vec![2, 3]);
    assert_eq!(cap.dtype().unwrap(), Dtype::F32);
    let rt_f32 = Tensor::from_dlpack(cap).expect("from_dlpack f32");
    assert_eq!(rt_f32.shape(), vec![2, 3]);
    assert_eq!(rt_f32.to_vec_f32().unwrap(), t_f32.to_vec_f32().unwrap());

    let t_f64 = Tensor::from_f64(&[1.5, -2.25, 3.125], &[3]);
    let rt_f64 = from_dlpack(to_dlpack(&t_f64).unwrap()).unwrap();
    assert_eq!(rt_f64.dtype(), Dtype::F64);
    assert_eq!(rt_f64.to_vec_f64().unwrap(), vec![1.5, -2.25, 3.125]);

    let t_bf16 = Tensor::from_f32(&[1.0, -2.0, 0.5, 4.0], &[2, 2]).to_bf16();
    let rt_bf16 = from_dlpack(to_dlpack(&t_bf16).unwrap()).unwrap();
    assert_eq!(rt_bf16.dtype(), Dtype::BF16);
    assert_eq!(
        rt_bf16.to_raw_bytes().unwrap(),
        t_bf16.to_raw_bytes().unwrap()
    );

    let t_f16 = Tensor::from_f32(&[0.25, -1.5, 2.0, 8.0], &[2, 2]).to_f16();
    let rt_f16 = from_dlpack(to_dlpack(&t_f16).unwrap()).unwrap();
    assert_eq!(rt_f16.dtype(), Dtype::F16);
    assert_eq!(
        rt_f16.to_raw_bytes().unwrap(),
        t_f16.to_raw_bytes().unwrap()
    );

    let t_i16 = Tensor::from_i16(&[-32000, 0, 1234, 32000], &[4]);
    let rt_i16 = from_dlpack(to_dlpack(&t_i16).unwrap()).unwrap();
    assert_eq!(rt_i16.dtype(), Dtype::I16);
    assert_eq!(
        rt_i16.to_raw_bytes().unwrap(),
        t_i16.to_raw_bytes().unwrap()
    );

    let t_i8 = Tensor::from_i8(&[-128, -1, 0, 127], &[2, 2]);
    let rt_i8 = from_dlpack(to_dlpack(&t_i8).unwrap()).unwrap();
    assert_eq!(rt_i8.dtype(), Dtype::I8);
    assert_eq!(rt_i8.to_raw_bytes().unwrap(), t_i8.to_raw_bytes().unwrap());

    let t_u8 = Tensor::from_u8(&[0, 42, 200, 255], &[4]);
    let rt_u8 = from_dlpack(to_dlpack(&t_u8).unwrap()).unwrap();
    assert_eq!(rt_u8.dtype(), Dtype::U8);
    assert_eq!(rt_u8.to_raw_bytes().unwrap(), t_u8.to_raw_bytes().unwrap());

    let t_bool = Tensor::from_bool(&[true, false, true, false], &[2, 2]);
    let rt_bool = from_dlpack(to_dlpack(&t_bool).unwrap()).unwrap();
    assert_eq!(rt_bool.dtype(), Dtype::I1);
    assert_eq!(
        rt_bool.to_raw_bytes().unwrap(),
        t_bool.to_raw_bytes().unwrap()
    );

    static DELETER_CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn test_deleter(ptr: *mut DLManagedTensor) {
        DELETER_CALLS.fetch_add(1, Ordering::SeqCst);
        unsafe {
            let _ = Box::from_raw(ptr);
        }
    }

    let mut backing: Vec<f32> = vec![99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut shape: [i64; 2] = [2, 3];
    let mut strides: [i64; 2] = [1, 2];
    let managed = Box::into_raw(Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: backing.as_mut_ptr() as *mut std::ffi::c_void,
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: 2,
            dtype: DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            },
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: 4,
        },
        manager_ctx: std::ptr::null_mut(),
        deleter: Some(test_deleter),
    }));

    let imported = unsafe { Tensor::from_dlpack_ptr(managed) }.expect("strided dlpack import");
    assert_eq!(DELETER_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(imported.shape(), vec![2, 3]);

    assert_eq!(
        imported.to_vec_f32().unwrap(),
        vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
}

#[test]
fn scoped_weight_loader_lora_posttrain_and_candle_hf_export() {
    use std::collections::BTreeMap;

    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");
    manual_seed(99);

    let base_dir = std::env::temp_dir().join(format!("jacobi_hf_base_{}", std::process::id()));
    let out_dir = std::env::temp_dir().join(format!("jacobi_hf_out_{}", std::process::id()));
    std::fs::create_dir_all(&base_dir).unwrap();

    let mut raw_hf = BTreeMap::new();
    let emb_w = Tensor::randn(&[8, 6]);
    let norm_w = Tensor::ones(&[6]);
    let q_w_hf = Tensor::randn(&[4, 6]);
    let q_b_hf = Tensor::from_f32(&[0.1, -0.2, 0.3, -0.4], &[4]);
    raw_hf.insert("model.embed_tokens.weight".to_string(), emb_w.clone());
    raw_hf.insert("model.layers.0.input_layernorm.weight".to_string(), norm_w);
    raw_hf.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        q_w_hf.clone(),
    );
    raw_hf.insert(
        "model.layers.0.self_attn.q_proj.bias".to_string(),
        q_b_hf.clone(),
    );
    jacobi::io::safetensors::save_map(&raw_hf, base_dir.join("model.safetensors")).unwrap();

    let w = WeightLoader::from_dir(&base_dir).expect("WeightLoader::from_dir");
    assert!(w.contains("model.embed_tokens.weight"));
    let embed = w.embedding("model.embed_tokens").expect("embedding");
    assert_eq!(embed.w.shape(), vec![8, 6]);

    let blk0 = w.pp("model.layers").pp(0);
    let norm = blk0.rms_norm("input_layernorm", 1e-6).expect("rms_norm");
    let q_base = blk0.linear("self_attn.q_proj").expect("linear");
    assert_eq!(q_base.w.shape(), vec![6, 4]);

    let x = Tensor::randn(&[16, 6]);
    let target = Tensor::randn(&[16, 4]);
    let base_out_before = q_base.forward(&x).to_vec_f32().unwrap();
    let base_w_before = q_base.w.to_vec_f32().unwrap();

    let mut lora = LoraLinear::from_linear(q_base, 4, 8.0);

    let lora_init_out = lora.forward(&x).to_vec_f32().unwrap();
    for (a, b) in base_out_before.iter().zip(&lora_init_out) {
        assert!((a - b).abs() < 1e-5, "LoRA init mismatch: {a} vs {b}");
    }

    let mut opt = AdamW::new(&lora, 5e-2);
    let step = jit(move |(mut m, mut o): (LoraLinear, AdamW<LoraLinear>)| {
        let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &target), &m);
        o.step(&mut m, &grads);
        (m, o, loss)
    });

    let mut loss0 = 0.0f32;
    let mut loss_end = 0.0f32;
    for i in 0..20 {
        let l;
        (lora, opt, l) = step.call((lora, opt)).expect("lora step");
        let v = l.item_f32().unwrap();
        if i == 0 {
            loss0 = v;
        }
        loss_end = v;
    }
    assert!(
        loss_end < loss0 * 0.6,
        "LoRA loss did not decrease: {loss0} -> {loss_end}"
    );

    let base_w_after = lora.base_w.to_vec_f32().unwrap();
    for (a, b) in base_w_before.iter().zip(&base_w_after) {
        assert!((a - b).abs() < 1e-6, "base_w should remain frozen");
    }

    let probe = Tensor::randn(&[2, 6]);
    let trained_out = lora.forward(&probe).to_vec_f32().unwrap();

    let mut exporter = HfExporter::new().dtype(Dtype::BF16);
    exporter.add_embedding("model.embed_tokens", &embed);
    exporter.add_rms_norm("model.layers.0.input_layernorm", &norm);
    exporter.add_lora_merged("model.layers.0.self_attn.q_proj", &lora, true);
    exporter.save_dir(&out_dir, None).expect("save_dir");

    let meta = jacobi::io::safetensors::read_metadata(out_dir.join("model.safetensors")).unwrap();
    assert_eq!(meta.get("format").map(String::as_str), Some("pt"));

    let reloaded = WeightLoader::from_dir(&out_dir).expect("reload exported dir");
    let raw_q = reloaded
        .tensor("model.layers.0.self_attn.q_proj.weight")
        .unwrap();
    assert_eq!(raw_q.dtype(), Dtype::BF16);
    assert_eq!(raw_q.shape(), vec![4, 6]);

    let q_reloaded = reloaded
        .dtype(Dtype::F32)
        .pp("model.layers.0")
        .linear("self_attn.q_proj")
        .unwrap();
    let reloaded_out = q_reloaded.forward(&probe).to_vec_f32().unwrap();
    for (a, b) in trained_out.iter().zip(&reloaded_out) {
        assert!(
            (a - b).abs() < 5e-2,
            "merged BF16 export mismatch: {a} vs {b}"
        );
    }

    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn streaming_safetensors_save_and_weight_loader_device() {
    use std::collections::{BTreeMap, HashMap};

    use_backend(Backend::Cpu).expect("CPU backend");
    let path = std::env::temp_dir().join(format!(
        "jacobi_stream_st_{}.safetensors",
        std::process::id()
    ));

    let mut tensors = BTreeMap::new();
    tensors.insert("f32".to_string(), Tensor::from_f32(&[1.25, -2.5], &[2]));
    tensors.insert("f64".to_string(), Tensor::from_f64(&[3.5, 4.75], &[2]));
    tensors.insert(
        "bf16".to_string(),
        Tensor::from_bf16(&[(1.5f32.to_bits() >> 16) as u16, 0x4000], &[2]).unwrap(),
    );
    tensors.insert(
        "f16".to_string(),
        Tensor::from_f16(&[0x3c00, 0xc000], &[2]).unwrap(),
    );
    tensors.insert("i8".to_string(), Tensor::from_i8(&[-7, 12], &[2]));
    tensors.insert("i16".to_string(), Tensor::from_i16(&[-320, 512], &[2]));
    tensors.insert("i32".to_string(), Tensor::from_i32(&[-100, 200], &[2]));
    let big = (1i64 << 55) + 77;
    tensors.insert("i64".to_string(), Tensor::from_i64(&[big, -big], &[2]));
    tensors.insert("u8".to_string(), Tensor::from_u8(&[0, 255], &[2]));
    tensors.insert("u32".to_string(), Tensor::from_u32(&[1, 999_999], &[2]));
    tensors.insert("bool".to_string(), Tensor::from_bool(&[true, false], &[2]));

    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    meta.insert("version".to_string(), "test".to_string());
    jacobi::io::safetensors::save_map_with_metadata(&tensors, Some(meta), &path).unwrap();

    let got_meta = jacobi::io::safetensors::read_metadata(&path).unwrap();
    assert_eq!(got_meta.get("format").map(String::as_str), Some("pt"));
    assert_eq!(got_meta.get("version").map(String::as_str), Some("test"));

    let loader = WeightLoader::from_file(&path).unwrap().device(0);
    assert_eq!(
        loader.tensor("f32").unwrap().to_vec_f32().unwrap(),
        vec![1.25, -2.5]
    );
    assert_eq!(
        loader.tensor("f64").unwrap().to_vec_f64().unwrap(),
        vec![3.5, 4.75]
    );
    assert_eq!(loader.tensor("bf16").unwrap().dtype(), Dtype::BF16);
    assert_eq!(loader.tensor("f16").unwrap().dtype(), Dtype::F16);
    assert_eq!(
        loader.tensor("i64").unwrap().to_vec_i64().unwrap(),
        vec![big, -big]
    );
    assert_eq!(
        loader.tensor("i16").unwrap().to_vec_i32().unwrap(),
        vec![-320, 512]
    );
    assert_eq!(
        loader.tensor("bool").unwrap().to_vec_i32().unwrap(),
        vec![1, 0]
    );
    assert_eq!(loader.tensor("f32").unwrap().device_index().unwrap(), 0);

    let _ = std::fs::remove_file(&path);
}
