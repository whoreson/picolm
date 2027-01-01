/* safetensors model loader for PicoLM - loads from HF safetensors format.
 * Uses csafetensors.c/h from qwen3.5-c for mmap + header parsing.
 * Uses PicoLM's cJSON for config.json and tokenizer.json parsing. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <unistd.h>
#ifndef PICOLM_DOS
#include <sys/mman.h>
#endif
#else
#include <io.h>
#define F_OK 0
#define access _access
#endif

#include "model.h"
#include "quant.h"
#include "csafetensors.h"
#include "cJSON.h"

typedef struct {
    const char *filename;
    uint8_t *mmap_addr;
    size_t mmap_size;
    int fd;
} st_file_t;

#define MAX_ST_FILES 16

typedef struct {
    st_file_t files[MAX_ST_FILES];
    int n_files;
    csafetensors_t st_handles[MAX_ST_FILES];
} st_state_t;

static int json_get_int(cJSON *v, int default_val) {
    if (!v || !cJSON_IsNumber(v)) return default_val;
    return (int)cJSON_GetNumberValue(v);
}

/* Hieronymus-2.4M: parse the custom config.json (D/L/H/KVH/HID/CTX/VOCAB,
 * loop + engram params). Returns 1 if this is a Hieronymus model (and the
 * config is populated), 0 otherwise. */
static int load_config_hieronymus(const char *model_dir, cJSON *cfg_json,
                                  model_config_t *cfg) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 0) { fclose(f); return 0; }
    size_t size = (size_t)fsize;
    char *js = (char *)malloc(size + 1);
    if (!js) { fclose(f); return 0; }
    if (fread(js, 1, size, f) != size) { free(js); fclose(f); return 0; }
    js[size] = '\0';
    fclose(f);
    if (!strstr(js, "hieronymus")) { free(js); return 0; }

    int D   = json_get_int(cJSON_GetObjectItem(cfg_json, "D"), 0);
    int L   = json_get_int(cJSON_GetObjectItem(cfg_json, "L"), 0);
    int H   = json_get_int(cJSON_GetObjectItem(cfg_json, "H"), 0);
    int KVH = json_get_int(cJSON_GetObjectItem(cfg_json, "KVH"), 0);
    int HID = json_get_int(cJSON_GetObjectItem(cfg_json, "HID"), 0);
    int VOCAB = json_get_int(cJSON_GetObjectItem(cfg_json, "VOCAB"), 0);
    int LS  = json_get_int(cJSON_GetObjectItem(cfg_json, "loop_start"), 0);
    int LE  = json_get_int(cJSON_GetObjectItem(cfg_json, "loop_end"), 0);
    int LT  = json_get_int(cJSON_GetObjectItem(cfg_json, "loop_times"), 1);
    int passes = json_get_int(cJSON_GetObjectItem(cfg_json, "layer_passes"), 0);
    int is_v3 = 0;
    {
        cJSON *mt = cJSON_GetObjectItem(cfg_json, "model_type");
        if (mt && cJSON_IsString(mt) && strstr(mt->valuestring, "9.9")) is_v3 = 1;
        cJSON *arch = cJSON_GetObjectItem(cfg_json, "arch");
        if (arch && cJSON_IsString(arch) && !strcmp(arch->valuestring, "v3")) is_v3 = 1;
    }
    free(js);
    if (D <= 0 || L <= 0 || H <= 0 || KVH <= 0 || VOCAB <= 0) return 0;
    if (passes <= 0) passes = L + (LT - 1) * (LE - LS);

    memset(cfg, 0, sizeof(*cfg));
    cfg->is_hieronymus = 1;
    cfg->hiero_v3 = is_v3;
    cfg->n_embd   = D;
    cfg->n_ffn    = HID;
    cfg->n_heads  = H;
    cfg->n_kv_heads = KVH;
    cfg->vocab_size = VOCAB;
    cfg->head_dim   = D / H;
    cfg->n_layers   = passes;         /* number of PASSES (each has own KV) */
    cfg->hiero_loop_start = LS;
    cfg->hiero_loop_end   = LE;
    cfg->hiero_loop_times = LT;
    if (is_v3) {
        cfg->hiero_peri_ln   = (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "peri_ln"));
        cfg->hiero_canon_a   = (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "canon_a"));
        cfg->hiero_val_res  = (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "val_res"));
        cfg->hiero_head_gate = (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "head_gate"));
        cfg->hiero_ngram_ple = (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "ngram_ple"));
        cfg->hiero_qk_norm   = (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "qk_norm"));
        cfg->hiero_relu2 = 1;
        cfg->hiero_ple_edim = json_get_int(cJSON_GetObjectItem(cfg_json, "ple_edim"), 64);
        cfg->hiero_ple_head_dim = json_get_int(cJSON_GetObjectItem(cfg_json, "ple_head_dim"), 8);
        cJSON *sites = cJSON_GetObjectItem(cfg_json, "ple_sites");
        if (sites && cJSON_IsArray(sites)) {
            int n = 0;
            for (cJSON *e = sites->child; e && n < 16; e = e->next)
                cfg->hiero_ple_sites[n++] = (int)cJSON_GetNumberValue(e);
            cfg->hiero_n_ple_sites = n;
        }
        cJSON *pr = cJSON_GetObjectItem(cfg_json, "ple_primes");
        if (pr && cJSON_IsArray(pr)) {
            int n = 0;
            for (cJSON *e = pr->child; e && n < 8; e = e->next)
                cfg->hiero_ple_primes[n++] = (int)cJSON_GetNumberValue(e);
        }
    }
    cfg->hiero_relu2 = cfg->hiero_relu2 || (int)cJSON_IsTrue(cJSON_GetObjectItem(cfg_json, "relu2"));
    cfg->rms_norm_eps = 1e-5f;
    cfg->rope_freq_base = 10000.0f;
    cfg->rope_type = 0;              /* llama pairwise */
    cfg->rope_scaling_type = 1;      /* linear (no-op) */
    cfg->rope_freq_scale = 1.0f;
    cfg->rope_attn_factor = 1.0f;
    cfg->rope_beta_fast = 32.0f;
    cfg->rope_beta_slow = 1.0f;
    cfg->rope_ext_factor = -1.0f;
    cfg->rope_yarn_attn_factor = 1.0f;
    for (int i = 0; i < cfg->n_layers; i++) cfg->layer_type[i] = 0;
    return 1;
}

/* Daughter (EIM1): detect the config.json shape {"config": {...}, "vocab": [...]},
 * parse the nested config object and the char vocab. Returns 1 if this is a
 * Daughter model (and cfg is populated), 0 otherwise. */
static int load_config_daughter(const char *model_dir, cJSON *root,
                                model_config_t *cfg) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 0) { fclose(f); return 0; }
    size_t size = (size_t)fsize;
    char *js = (char *)malloc(size + 1);
    if (!js) { fclose(f); return 0; }
    if (fread(js, 1, size, f) != size) { free(js); fclose(f); return 0; }
    js[size] = '\0';
    fclose(f);
    /* Detection: the top-level "config" object carries "period" (no other
     * safetensors model uses that key). */
    if (!strstr(js, "\"period\"")) { free(js); return 0; }
    free(js);

    cJSON *c = cJSON_GetObjectItem(root, "config");
    if (!c || !cJSON_IsObject(c)) return 0;
    int vocab  = json_get_int(cJSON_GetObjectItem(c, "vocab"), 0);
    int width  = json_get_int(cJSON_GetObjectItem(c, "width"), 0);
    int period = json_get_int(cJSON_GetObjectItem(c, "period"), 0);
    int heads  = json_get_int(cJSON_GetObjectItem(c, "heads"), 0);
    int layers = json_get_int(cJSON_GetObjectItem(c, "layers"), 0);
    if (vocab <= 0 || width <= 0 || period <= 0 || heads <= 0 || layers <= 0)
        return 0;

    memset(cfg, 0, sizeof(*cfg));
    cfg->is_daughter = 1;
    cfg->n_embd      = width;
    cfg->n_ffn       = width;          /* ReLU MLP: [width, width] */
    cfg->n_heads     = heads;
    cfg->n_kv_heads  = heads;
    cfg->head_dim    = width / heads;  /* unused by the forward (per-head
                                          projections are full-width) */
    cfg->vocab_size  = vocab;
    cfg->n_layers    = layers;
    cfg->daughter_period = period;
    cfg->rms_norm_eps    = 1e-6f;      /* gainless rms_norm(x) eps */
    cfg->rope_freq_base  = 10000.0f;   /* unused (no RoPE) */
    cfg->rope_type       = 0;
    cfg->rope_scaling_type = 1;
    cfg->rope_freq_scale   = 1.0f;
    cfg->rope_attn_factor  = 1.0f;
    cfg->rope_beta_fast    = 32.0f;
    cfg->rope_beta_slow    = 1.0f;
    cfg->rope_ext_factor   = -1.0f;
    cfg->rope_yarn_attn_factor = 1.0f;
    for (int i = 0; i < cfg->n_layers; i++) cfg->layer_type[i] = 0;
    return 1;
}

static int load_config_safetensors(const char *model_dir, model_config_t *cfg) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 0) { fclose(f); return -1; }
    size_t size = (size_t)fsize;
    char *json_str = (char *)malloc(size + 1);
    if (!json_str) { fclose(f); return -1; }
    if (fread(json_str, 1, size, f) != (size_t)size) { free(json_str); fclose(f); return -1; }
    json_str[size] = '\0';
    fclose(f);

    cJSON *root = cJSON_Parse(json_str);
    free(json_str);
    if (!root) return -1;

    cJSON *cfg_json = cJSON_GetObjectItem(root, "text_config");
    if (!cfg_json || !cJSON_IsObject(cfg_json)) cfg_json = root;

    /* Hieronymus-2.4M uses a custom config schema; handle it and bail out. */
    if (load_config_hieronymus(model_dir, cfg_json, cfg)) {
        cJSON_Delete(root);
        return 0;
    }
    /* Daughter (EIM1): nested {"config": {...}, "vocab": [...]} schema. */
    if (load_config_daughter(model_dir, root, cfg)) {
        cJSON_Delete(root);
        return 0;
    }

    memset(cfg, 0, sizeof(*cfg));
    cfg->n_embd         = json_get_int(cJSON_GetObjectItem(cfg_json, "hidden_size"), 0);
    cfg->n_ffn          = json_get_int(cJSON_GetObjectItem(cfg_json, "intermediate_size"), 0);
    cfg->n_heads        = json_get_int(cJSON_GetObjectItem(cfg_json, "num_attention_heads"), 0);
    cfg->n_kv_heads     = json_get_int(cJSON_GetObjectItem(cfg_json, "num_key_value_heads"), 0);
    cfg->n_layers       = json_get_int(cJSON_GetObjectItem(cfg_json, "num_hidden_layers"), 0);
    cfg->vocab_size     = json_get_int(cJSON_GetObjectItem(cfg_json, "vocab_size"), 0);
    cfg->head_dim       = json_get_int(cJSON_GetObjectItem(cfg_json, "head_dim"), 0);
    if (cfg->head_dim == 0) cfg->head_dim = cfg->n_embd / cfg->n_heads;
    cfg->rms_norm_eps   = (float)cJSON_GetNumberValue(cJSON_GetObjectItem(cfg_json, "rms_norm_eps"));
    if (cfg->rms_norm_eps == 0) cfg->rms_norm_eps = 1e-6f;
    #if 0
    /* cJSON-based rope parameter extraction (disabled: cJSON corrupts valuestring in large configs) */
    {
        cJSON *rt = cJSON_GetObjectItem(cfg_json, "rope_theta");
        if (rt && cJSON_IsNumber(rt) && !cJSON_IsNull(rt)) {
            cfg->rope_freq_base = (float)cJSON_GetNumberValue(rt);
        } else {
            cJSON *rp = cJSON_GetObjectItem(cfg_json, "rope_parameters");
            if (rp && cJSON_IsObject(rp)) {
                cJSON *rpt = cJSON_GetObjectItem(rp, "rope_theta");
                if (rpt && cJSON_IsNumber(rpt) && !cJSON_IsNull(rpt)) {
                    cfg->rope_freq_base = (float)cJSON_GetNumberValue(rpt);
                }
                cJSON *prf = cJSON_GetObjectItem(rp, "partial_rotary_factor");
                if (prf && cJSON_IsNumber(prf) && !cJSON_IsNull(prf)) {
                    float prf_val = (float)cJSON_GetNumberValue(prf);
                    cfg->rope_dim = (int)((float)cfg->head_dim * prf_val + 0.5f);
                }
            }
        }
    }
#endif
    cfg->rope_freq_base = (float)cJSON_GetNumberValue(cJSON_GetObjectItem(cfg_json, "rope_theta"));
    if (cfg->rope_freq_base <= 0.0f) cfg->rope_freq_base = 10000.0f;

    /* Qwen3.5 nests rope params under rope_parameters, not at top level.
     * Use raw strstr to avoid cJSON corruption of valuestring in large configs. */
    {
        char cfg_path[1024];
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
        FILE *cf = fopen(cfg_path, "r");
        if (cf) {
            fseek(cf, 0, SEEK_END);
            long csz_l = ftell(cf);
            fseek(cf, 0, SEEK_SET);
            if (csz_l < 0) csz_l = 0;
            size_t csz = (size_t)csz_l;
            char *cbuf = malloc(csz + 1);
            if (cbuf) {
                { size_t _r = fread(cbuf, 1, csz, cf); (void)_r; }
                cbuf[csz] = '\0';
                /* Try rope_parameters block first (Qwen3.5), then top-level */
                char *rp = strstr(cbuf, "\"rope_parameters\"");
                if (!rp) rp = cbuf;
                char *rt = strstr(rp, "\"rope_theta\"");
                if (rt) {
                    char *colon = strchr(rt + 12, ':');
                    if (colon) cfg->rope_freq_base = (float)strtod(colon + 1, NULL);
                }
                /* partial_rotary_factor is for MTP multi-rope, not for the main
                 * transformer RoPE. The main transformer applies RoPE to the
                 * full head_dim. Skip this to let rope_dim default to 0 (=head_dim). */
                free(cbuf);
            }
            fclose(cf);
        }
    }
    if (cfg->rope_freq_base <= 0.0f) cfg->rope_freq_base = 10000.0f;

    cfg->ssm_d_conv     = json_get_int(cJSON_GetObjectItem(cfg_json, "linear_conv_kernel_dim"), 4);
    cfg->ssm_d_state    = json_get_int(cJSON_GetObjectItem(cfg_json, "linear_key_head_dim"), 128);
    cfg->ssm_n_group    = json_get_int(cJSON_GetObjectItem(cfg_json, "linear_num_key_heads"), 0);
    cfg->ssm_dt_rank    = json_get_int(cJSON_GetObjectItem(cfg_json, "linear_num_value_heads"), 0);
    cfg->ssm_d_inner    = json_get_int(cJSON_GetObjectItem(cfg_json, "linear_value_head_dim"), 0);
    /* Compute value_dim = head_v_dim * n_v_heads */
    if (cfg->ssm_d_inner > 0 && cfg->ssm_dt_rank > 0)
        cfg->ssm_d_inner *= cfg->ssm_dt_rank;
    cfg->has_ssm = cfg->ssm_n_group > 0;

    /* Default: all attention layers. Qwen3.5 pattern: SSM SSM SSM ATTN */
    for (int i = 0; i < cfg->n_layers; i++)
        cfg->layer_type[i] = cfg->has_ssm ? (i >= 3 && (i - 3) % 4 == 0) ? 0 : 1 : 0;

    cJSON_Delete(root);
    return 0;
}

/* Detect naming convention: some models use "model.language_model.layers." (Qwen)
   others use "model.layers." (Llama/SmolLM). Try both. */
static const void *find_tensor(st_state_t *st, const char *name, int *out_type) {
    for (int f = 0; f < st->n_files; f++) {
        const csafetensors_tensor_t *tensor = csafetensors_get_tensor(st->st_handles + f, name);
        if (tensor) {
            const uint8_t *data = csafetensors_get_tensor_data(st->st_handles + f, tensor);
            if (tensor->dtype == CSAFETENSORS_DTYPE_BFLOAT16) *out_type = GGUF_TYPE_BF16;
            else if (tensor->dtype == CSAFETENSORS_DTYPE_FLOAT16) *out_type = GGUF_TYPE_F16;
            else if (tensor->dtype == CSAFETENSORS_DTYPE_FLOAT32) *out_type = GGUF_TYPE_F32;
            else if (tensor->dtype == CSAFETENSORS_DTYPE_INT64) *out_type = GGUF_TYPE_F32; /* placeholder: I64 tensors (canon_lut) are read as int64_t* directly */
            else return NULL;
            return data;
        }
    }
    /* Try alternative prefix: replace "model.language_model." with "model." */
    char alt[512];
    const char *src = name;
    char *dst = alt;
    while (*src) {
        if (strncmp(src, "model.language_model.", 21) == 0) {
            strcpy(dst, "model.");
            dst += 6;
            src += 21;
        } else {
            *dst++ = *src++;
        }
    }
    *dst = '\0';
    for (int f = 0; f < st->n_files; f++) {
        const csafetensors_tensor_t *tensor = csafetensors_get_tensor(st->st_handles + f, alt);
        if (tensor) {
            const uint8_t *data = csafetensors_get_tensor_data(st->st_handles + f, tensor);
            if (tensor->dtype == CSAFETENSORS_DTYPE_BFLOAT16) *out_type = GGUF_TYPE_BF16;
            else if (tensor->dtype == CSAFETENSORS_DTYPE_FLOAT16) *out_type = GGUF_TYPE_F16;
            else if (tensor->dtype == CSAFETENSORS_DTYPE_FLOAT32) *out_type = GGUF_TYPE_F32;
            else if (tensor->dtype == CSAFETENSORS_DTYPE_INT64) *out_type = GGUF_TYPE_F32; /* placeholder: I64 tensors (canon_lut) are read as int64_t* directly */
            else return NULL;
            return data;
        }
    }
    return NULL;
}

static int load_safetensors_files(const char *model_dir, st_state_t *st) {
    memset(st, 0, sizeof(*st));
    char path[4096];
    st->n_files = 0;

    /* Try to load model.safetensors-*.safetensors files by globbing. */
    snprintf(path, sizeof(path), "%s/model.safetensors", model_dir);
    if (access(path, F_OK) == 0) {
        if (csafetensors_mmap_from_file(path, st->st_handles + st->n_files) == CSAFETENSORS_SUCCESS) {
            st->n_files++;
            return 0;
        }
    }

    /* Try sharded files */
    for (int i = 1; i <= 16 && st->n_files < MAX_ST_FILES; i++) {
        int loaded = 0;
        for (int n = 2; n <= 16; n++) {
            snprintf(path, sizeof(path), "%s/model.safetensors-%05d-of-%05d.safetensors",
                     model_dir, i, n);
            if (access(path, F_OK) == 0) {
                if (csafetensors_mmap_from_file(path, st->st_handles + st->n_files) == CSAFETENSORS_SUCCESS) {
                    st->n_files++;
                    loaded = 1;
                    break;
                }
            }
        }
        if (!loaded) break;
    }

    if (st->n_files == 0) {
        fprintf(stderr, "ERROR: no safetensors files found in '%s'\n", model_dir);
        return -1;
    }
    return 0;
}

static int map_tensors_safetensors(st_state_t *st, model_t *m) {
    model_config_t *cfg = &m->config;
    model_weights_t *w = &m->weights;
    char name[512];
    int type;

    snprintf(name, sizeof(name), "model.language_model.embed_tokens.weight");
    w->token_embd = find_tensor(st, name, &type); w->type_token_embd = type;

    snprintf(name, sizeof(name), "model.language_model.norm.weight");
    w->output_norm = find_tensor(st, name, &type); w->type_output_norm = type;

    snprintf(name, sizeof(name), "lm_head.weight");
    w->output = find_tensor(st, name, &type);
    if (!w->output) { w->output = w->token_embd; w->type_output = w->type_token_embd; }
    else w->type_output = type;

    for (int l = 0; l < cfg->n_layers; l++) {
        layer_weights_t *lw = &w->layers[l];
        snprintf(name, sizeof(name), "model.language_model.layers.%d.input_layernorm.weight", l);
        lw->attn_norm = find_tensor(st, name, &type); lw->type_attn_norm = type;

        snprintf(name, sizeof(name), "model.language_model.layers.%d.post_attention_layernorm.weight", l);
        lw->post_attn_norm = find_tensor(st, name, &type); lw->type_post_attn_norm = type;

        snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.gate_proj.weight", l);
        lw->ffn_gate = find_tensor(st, name, &type); lw->type_ffn_gate = type;
        snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.up_proj.weight", l);
        lw->ffn_up = find_tensor(st, name, &type); lw->type_ffn_up = type;
        snprintf(name, sizeof(name), "model.language_model.layers.%d.mlp.down_proj.weight", l);
        lw->ffn_down = find_tensor(st, name, &type); lw->type_ffn_down = type;

        if (cfg->layer_type[l] == 0) {
            lw->is_attn_layer = 1;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.q_proj.weight", l);
            lw->attn_q = find_tensor(st, name, &type); lw->type_attn_q = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.k_proj.weight", l);
            lw->attn_k = find_tensor(st, name, &type); lw->type_attn_k = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.v_proj.weight", l);
            lw->attn_v = find_tensor(st, name, &type); lw->type_attn_v = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.o_proj.weight", l);
            lw->attn_output = find_tensor(st, name, &type); lw->type_attn_output = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.q_norm.weight", l);
            lw->attn_q_norm = find_tensor(st, name, &type); lw->type_attn_q_norm = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.self_attn.k_norm.weight", l);
            lw->attn_k_norm = find_tensor(st, name, &type); lw->type_attn_k_norm = type;
        } else {
            lw->is_attn_layer = 0;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.in_proj_qkv.weight", l);
            lw->attn_qkv = find_tensor(st, name, &type); lw->type_attn_qkv = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.in_proj_z.weight", l);
            lw->attn_gate_ssm = find_tensor(st, name, &type); lw->type_attn_gate_ssm = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.in_proj_a.weight", l);
            lw->ssm_alpha = find_tensor(st, name, &type); lw->type_ssm_alpha = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.in_proj_b.weight", l);
            lw->ssm_beta = find_tensor(st, name, &type); lw->type_ssm_beta = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.conv1d.weight", l);
            lw->ssm_conv1d = find_tensor(st, name, &type); lw->type_ssm_conv1d = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.dt_bias", l);
            lw->ssm_dt = find_tensor(st, name, &type); lw->type_ssm_dt = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.A_log", l);
            lw->ssm_a = find_tensor(st, name, &type); lw->type_ssm_a = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.norm.weight", l);
            lw->ssm_norm = find_tensor(st, name, &type); lw->type_ssm_norm = type;
            snprintf(name, sizeof(name), "model.language_model.layers.%d.linear_attn.out_proj.weight", l);
            lw->ssm_out = find_tensor(st, name, &type); lw->type_ssm_out = type;
        }
    }
    return 0;
}

static int load_tokenizer_safetensors(const char *model_dir, model_t *m) {
    char path[512];
    m->tok_bos_id = 1;
    m->tok_eos_id = 2;
    m->tok_space_marker = 1;

    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    FILE *cf = fopen(path, "r");
    if (cf) {
        fseek(cf, 0, SEEK_END);
        long csz_l = ftell(cf);
        fseek(cf, 0, SEEK_SET);
        if (csz_l < 0) csz_l = 0;
        size_t csz = (size_t)csz_l;
        char *cb = malloc(csz + 1);
        if (cb) {
            { size_t _r = fread(cb, 1, csz, cf); (void)_r; }
            cb[csz] = '\0';
            cJSON *cr = cJSON_ParseWithLength(cb, (size_t)csz);
            if (cr) {
                cJSON *v = cJSON_GetObjectItem(cr, "bos_token_id");
                if (v && cJSON_IsNumber(v)) m->tok_bos_id = (int)cJSON_GetNumberValue(v);
                v = cJSON_GetObjectItem(cr, "eos_token_id");
                if (v && cJSON_IsNumber(v)) m->tok_eos_id = (int)cJSON_GetNumberValue(v);
                cJSON_Delete(cr);
            }
            /* Detect model_type from raw config bytes (cJSON can corrupt strings in large configs) */
            if (strstr(cb, "\"model_type\"") && strstr(cb, "qwen")) m->tok_bos_id = 11;
            free(cb);
        }
        fclose(cf);
    }

    snprintf(path, sizeof(path), "%s/tokenizer_config.json", model_dir);
    FILE *tf = fopen(path, "r");
    if (tf) {
        fseek(tf, 0, SEEK_END);
        long tsz_l = ftell(tf);
        fseek(tf, 0, SEEK_SET);
        if (tsz_l < 0) tsz_l = 0;
        size_t tsz = (size_t)tsz_l;
        char *tb = malloc(tsz + 1);
        if (tb) {
            { size_t _r = fread(tb, 1, tsz, tf); (void)_r; }
            tb[tsz] = '\0';
            char *p = strstr(tb, "\"model_type\"");
            if (p) {
                if (strstr(p, "qwen")) {
                    m->tok_space_marker = 3;
                    m->tok_bos_id = 11; /* Qwen3.5 always uses BOS=11 */
                } else if (strstr(p, "smollm")) m->tok_space_marker = 2;
            }
            free(tb);
        }
        fclose(tf);
    }

    /* Parse vocab.json - character by character to handle both
     * single-line (SmolLM2) and multi-line (Qwen3.5) formats */
    m->tok_n_tokens = m->config.vocab_size;
    snprintf(path, sizeof(path), "%s/vocab.json", model_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 0) { fclose(f); return -1; }
    size_t vsz = (size_t)fsize;
    char *vbuf = malloc(vsz + 1);
    if (!vbuf) { fclose(f); return -1; }
    { size_t _r = fread(vbuf, 1, vsz, f); (void)_r; }
    vbuf[vsz] = '\0';
    fclose(f);

    m->tok_scores_data = malloc(m->tok_n_tokens * sizeof(float));
    if (!m->tok_scores_data) { free(vbuf); return -1; }
    memset((void *)(uintptr_t)m->tok_scores_data, 0, m->tok_n_tokens * sizeof(float));

    struct { uint64_t len; char *str; } *tok_arr = calloc(m->tok_n_tokens, sizeof(*tok_arr));
    if (!tok_arr) { free(vbuf); return -1; }

    /* Walk the JSON: {"<key>": <id>, "<key>": <id>, ...} */
    const char *p = vbuf;
    while (*p) {
        /* Find opening quote of key */
        while (*p && *p != '"') p++;
        if (*p != '"') break;
        p++;

        /* Read key string into buffer */
        unsigned char key[256];
        int ki = 0;
        while (*p && *p != '"' && ki < 254) {
            if (*p == '\\' && *(p+1)) {
                p++;
                switch (*p) {
                    case '"': key[ki++] = '"'; break;
                    case '\\': key[ki++] = '\\'; break;
                    case 'n': key[ki++] = '\n'; break;
                    case 't': key[ki++] = '\t'; break;
                    case 'r': key[ki++] = '\r'; break;
                    case '/': key[ki++] = '/'; break;
                    case 'u':
                        if (*(p+1) && *(p+2) && *(p+3) && *(p+4)) {
                            int hex = 0;
                            for (int h = 0; h < 4; h++) {
                                char c = *(p+1+h);
                                hex = hex * 16 + (c >= '0' && c <= '9' ? c - '0' :
                                          c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                                          c >= 'A' && c <= 'F' ? c - 'A' + 10 : 0);
                            }
                            if (hex < 0x80) key[ki++] = (unsigned char)hex;
                            else if (hex < 0x800) { key[ki++] = (unsigned char)(0xC0 | (hex >> 6)); key[ki++] = (unsigned char)(0x80 | (hex & 0x3F)); }
                            else { key[ki++] = (unsigned char)(0xE0 | (hex >> 12)); key[ki++] = (unsigned char)(0x80 | ((hex >> 6) & 0x3F)); key[ki++] = (unsigned char)(0x80 | (hex & 0x3F)); }
                            p += 4;
                        }
                        break;
                    default: key[ki++] = *p; break;
                }
            } else {
                key[ki++] = *p;
            }
            p++;
        }
        key[ki] = '\0';
        if (*p != '"') break;
        p++;

        /* Skip to colon */
        while (*p && *p != ':') p++;
        if (*p != ':') break;
        p++;

        /* Skip whitespace */
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;

        /* Parse integer token ID */
        int token_id = 0;
        while (*p >= '0' && *p <= '9') {
            token_id = token_id * 10 + (*p - '0');
            p++;
        }

        /* Skip comma */
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++;

        if (token_id >= 0 && token_id < (int)m->tok_n_tokens) {
            tok_arr[token_id].len = ki;
            tok_arr[token_id].str = malloc(ki + 1);
            if (tok_arr[token_id].str) {
                memcpy(tok_arr[token_id].str, key, ki);
                tok_arr[token_id].str[ki] = '\0';
            }
        }
    }
    free(vbuf);

    size_t total_size = 0;
    for (uint64_t i = 0; i < m->tok_n_tokens; i++) {
        total_size += tok_arr[i].str ? 8 + tok_arr[i].len : 8;
    }
    char *tok_buf = malloc(total_size + 1);
    if (!tok_buf) { free(tok_arr); return -1; }

    char *wp = tok_buf;
    for (uint64_t i = 0; i < m->tok_n_tokens; i++) {
        uint64_t slen = tok_arr[i].len;
        memcpy(wp, &slen, 8);
        wp += 8;
        if (tok_arr[i].str) {
            memcpy(wp, tok_arr[i].str, slen);
            wp += slen;
            free(tok_arr[i].str);
        }
    }
    *wp = '\0';
    free(tok_arr);
    m->tok_tokens_data = tok_buf;
    return 0;
}

/* Load an extra safetensors file (engram.safetensors) into the st handle as
 * the next file slot. Returns 0 on success. */
static int load_extra_safetensors(const char *model_dir, const char *fname,
                                  st_state_t *st) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", model_dir, fname);
    if (access(path, F_OK) != 0) return -1;
    if (st->n_files >= MAX_ST_FILES) return -1;
    if (csafetensors_mmap_from_file(path, st->st_handles + st->n_files)
            != CSAFETENSORS_SUCCESS) return -1;
    st->n_files++;
    return 0;
}

/* Map the Hieronymus tensors (model.safetensors + engram.safetensors) into
 * the weight struct, expanding the 7 physical blocks into 9 passes and wiring
 * the loop gates / loop norm gains / engram. */
static int map_tensors_hieronymus(st_state_t *st, model_t *m) {
    model_config_t *cfg = &m->config;
    model_weights_t *w = &m->weights;
    hieronymus_weights_t *hw = &w->hiero;
    const int LS = cfg->hiero_loop_start, LE = cfg->hiero_loop_end,
               LT = cfg->hiero_loop_times;
    char name[512];
    int type;

    /* Tied embedding table (also the LM head). */
    w->token_embd = find_tensor(st, "emb.weight", &type);
    w->type_token_embd = type;
    w->output = w->token_embd;
    w->type_output = w->type_token_embd;
    w->output_norm = find_tensor(st, "nf.g", &type);
    w->type_output_norm = type;

    /* Physical blocks 0..L-1. L = number of physical blocks. We don't store L
     * in the config (n_layers is the pass count), so recover it: the blocks go
     * 0..(LE-1), then loop, then LE..L-1. The max physical index is L-1. We
     * read blocks by scanning for the highest present index. */
    int L_phys = 0;
    for (int l = 0; l < MAX_LAYERS; l++) {
        snprintf(name, sizeof(name), "blocks.%d.q.weight", l);
        if (find_tensor(st, name, &type)) L_phys = l + 1;
        else break;
    }
    if (L_phys <= 0) { fprintf(stderr, "ERROR: hieronymus: no blocks found\n"); return -1; }

    /* Build the pass->block mapping: [0..LE-1] + (LT-1) repeats of [LS..LE-1]
     * + [LE..L_phys-1].  Fixed-size (MSVC has no VLAs) and bounded by MAX_LAYERS. */
    if (cfg->n_layers > MAX_LAYERS) {
        fprintf(stderr, "ERROR: hieronymus: %d passes exceeds MAX_LAYERS (%d)\n",
                cfg->n_layers, MAX_LAYERS);
        return -1;
    }
    int pass_block[MAX_LAYERS];
    int pi = 0;
    for (int l = 0; l < LE && pi < MAX_LAYERS; l++) pass_block[pi++] = l;
    for (int r = 0; r < LT - 1; r++)
        for (int l = LS; l < LE && pi < MAX_LAYERS; l++) pass_block[pi++] = l;
    for (int l = LE; l < L_phys && pi < MAX_LAYERS; l++) pass_block[pi++] = l;
    if (pi != cfg->n_layers) {
        fprintf(stderr, "ERROR: hieronymus pass count mismatch (%d vs %d)\n",
                pi, cfg->n_layers);
        return -1;
    }

    for (int p = 0; p < cfg->n_layers; p++) {
        int b = pass_block[p];
        layer_weights_t *lw = &w->layers[p];
        snprintf(name, sizeof(name), "blocks.%d.q.weight", b);
        lw->attn_q = find_tensor(st, name, &type); lw->type_attn_q = type;
        snprintf(name, sizeof(name), "blocks.%d.k.weight", b);
        lw->attn_k = find_tensor(st, name, &type); lw->type_attn_k = type;
        snprintf(name, sizeof(name), "blocks.%d.v.weight", b);
        lw->attn_v = find_tensor(st, name, &type); lw->type_attn_v = type;
        snprintf(name, sizeof(name), "blocks.%d.o.weight", b);
        lw->attn_output = find_tensor(st, name, &type); lw->type_attn_output = type;
        snprintf(name, sizeof(name), "blocks.%d.n1.g", b);
        lw->attn_norm = find_tensor(st, name, &type); lw->type_attn_norm = type;
        snprintf(name, sizeof(name), "blocks.%d.n2.g", b);
        lw->post_attn_norm = find_tensor(st, name, &type); lw->type_post_attn_norm = type;
        snprintf(name, sizeof(name), "blocks.%d.f1.weight", b);
        lw->ffn_gate = find_tensor(st, name, &type); lw->type_ffn_gate = type;
        snprintf(name, sizeof(name), "blocks.%d.f2.weight", b);
        lw->ffn_down = find_tensor(st, name, &type); lw->type_ffn_down = type;
        lw->is_attn_layer = 1;
    }

    if (cfg->hiero_v3) {
        /* Peri-LN gains (indexed by pass) and v3 globals. */
        hw->g1 = find_tensor(st, "g1", &type); hw->type_g1 = type;
        hw->g2 = find_tensor(st, "g2", &type); hw->type_g2 = type;
        hw->g1_post = find_tensor(st, "g1_post", &type); hw->type_g1_post = type;
        hw->g2_post = find_tensor(st, "g2_post", &type); hw->type_g2_post = type;
        hw->canon_w = find_tensor(st, "canon_w", &type); hw->type_canon_w = type;
        hw->v_lambdas = find_tensor(st, "v_lambdas", &type); hw->type_v_lambdas = type;
        hw->attn_gate_w = find_tensor(st, "attn_gate_w", &type); hw->type_attn_gate_w = type;
        hw->attn_gate_b = find_tensor(st, "attn_gate_b", &type); hw->type_attn_gate_b = type;
        /* QK-norm gains, pass-expanded like the block weights above:
         * w->layers[p] gets the physical block for pass p. */
        for (int p2 = 0; p2 < cfg->n_layers; p2++) {
            char nm[512];
            snprintf(nm, sizeof(nm), "blocks.%d.qn.g", pass_block[p2]);
            w->layers[p2].attn_q_norm = find_tensor(st, nm, &type);
            w->layers[p2].type_attn_q_norm = type;
            snprintf(nm, sizeof(nm), "blocks.%d.kn.g", pass_block[p2]);
            w->layers[p2].attn_k_norm = find_tensor(st, nm, &type);
            w->layers[p2].type_attn_k_norm = type;
        }
        /* PLE: table + canon_lut + sites. */
        hw->ple_n_sites = cfg->hiero_n_ple_sites;
        hw->ple_edim = cfg->hiero_ple_edim;
        hw->ple_head_dim = cfg->hiero_ple_head_dim;
        for (int i = 0; i < 8; i++) hw->ple_primes[i] = cfg->hiero_ple_primes[i];
        hw->ple_offs[0] = 0;
        for (int i = 1; i < 8; i++) hw->ple_offs[i] = hw->ple_offs[i - 1] + hw->ple_primes[i - 1];
        for (int i = 0; i < cfg->hiero_n_ple_sites && i < 16; i++)
            hw->ple_site_pass[i] = cfg->hiero_ple_sites[i];
        hw->ple_table = find_tensor(st, "ple_table.weight", &type);
        hw->type_ple_table = type;
        hw->canon_lut = find_tensor(st, "canon_lut", &type);
        hw->type_canon_lut = type;
        hw->canon_lut_i64 = (const int64_t *)hw->canon_lut;
        for (int si = 0; si < 4; si++) {
            hiero_ple_site_t *site = &hw->ple_sites[si];
            char nm[512];
            snprintf(nm, sizeof(nm), "ple_sites.%d.n_eng.g", si);
            site->n_eng = find_tensor(st, nm, &type); site->type_n_eng = type;
            snprintf(nm, sizeof(nm), "ple_sites.%d.w_g.weight", si);
            site->w_g = find_tensor(st, nm, &type); site->type_w_g = type;
            snprintf(nm, sizeof(nm), "ple_sites.%d.b_g", si);
            site->b_g = find_tensor(st, nm, &type); site->type_b_g = type;
            snprintf(nm, sizeof(nm), "ple_sites.%d.w_v.weight", si);
            site->w_v = find_tensor(st, nm, &type); site->type_w_v = type;
            snprintf(nm, sizeof(nm), "ple_sites.%d.g_eng_post", si);
            site->g_eng_post = find_tensor(st, nm, &type); site->type_g_eng_post = type;
        }
        if (!hw->g1 || !hw->g2 || !hw->g1_post || !hw->g2_post) {
            fprintf(stderr, "ERROR: hieronymus v3: missing peri-LN gains\n");
            return -1;
        }
    } else {
    /* Loop gates + per-loop-pass norm gains. The loop passes are the ones in
     * [LS,LE) that repeat; there are (LT-1)*(LE-LS) of them. */
    hw->n_loop = (LT - 1) * (LE - LS);
    if (hw->n_loop > 0) {
        const void *gates = find_tensor(st, "loop_gates", &type);
        hw->loop_g1 = find_tensor(st, "loop_g1", &type); hw->type_loop_g1 = type;
        hw->loop_g2 = find_tensor(st, "loop_g2", &type); hw->type_loop_g2 = type;
        /* loop_gates may be F32, F16 or BF16: dequantize into the float
         * array instead of assuming a float* layout. */
        if (gates) dequantize_row(gates, hw->loop_gate, hw->n_loop, type);
        else memset(hw->loop_gate, 0, sizeof(hw->loop_gate));
        /* map each loop pass to its pass index + gate value */
        int li = 0;
        for (int r = 0; r < LT - 1; r++)
            for (int l = LS; l < LE; l++) {
                int p = LE + r * (LE - LS) + (l - LS);  /* pass index */
                hw->loop_pass[li] = p;
                li++;
            }
    }

    /* Engram (engram.safetensors, loaded as a second file). */
    hw->eng_vlayer = LE + (LT - 1) * (LE - LS) - 1;
    hw->eng_post_loop = 1;
    hw->eng_buckets = 32768;
    hw->eng_dim = 64;
    hw->eng_table = find_tensor(st, "engram.table.weight", &type);
    hw->type_eng_table = type;
    hw->eng_proj = find_tensor(st, "engram.proj.weight", &type);
    hw->type_eng_proj = type;
    {
        const void *gs = find_tensor(st, "engram.gate_scale", &type);
        int t_gs = type;
        const void *gb = find_tensor(st, "engram.gate_bias", &type);
        /* F32/F16/BF16 scalar: dequantize instead of assuming float* */
        if (gs) dequantize_row(gs, &hw->eng_gate_scale, 1, t_gs);
        else hw->eng_gate_scale = 1.0f;
        if (gb) dequantize_row(gb, &hw->eng_gate_bias, 1, type);
        else hw->eng_gate_bias = 0.0f;
    }
    if (!hw->eng_table) {
        /* no engram file: disable it (model still runs, just without memory) */
        hw->eng_buckets = 0;
        hw->eng_vlayer = -1;
    }
    if (getenv("PICOLM_ENG_DUMP") && hw->type_eng_proj == GGUF_TYPE_F32
        && hw->type_eng_table == GGUF_TYPE_F32) {
        const float *pj = (const float *)hw->eng_proj;
        const float *tb = (const float *)hw->eng_table;
        float pmax=-1e30f,pmin=1e30f; int pfin=0;
        for (int i=0;i<192*64;i++){float a=pj[i]; if(a>pmax)pmax=a; if(a<pmin)pmin=a; if(a<1e6f&&a>-1e6f)pfin++;}
        float tmax=-1e30f,tmin=1e30f; int tfin=0;
        for (int i=0;i<32768*64;i++){float a=tb[i]; if(a>tmax)tmax=a; if(a<tmin)tmin=a; if(a<1e6f&&a>-1e6f)tfin++;}
        fprintf(stderr,"[ENGDUMP] proj: max=%.4g min=%.4g finite=%d/12288 p0..3=%.3f %.3f %.3f %.3f\n",pmax,pmin,pfin,pj[0],pj[1],pj[2],pj[3]);
        fprintf(stderr,"[ENGDUMP] table: max=%.4g min=%.4g finite=%d/2097152 t0..3=%.3f %.3f %.3f %.3f\n",tmax,tmin,tfin,tb[0],tb[1],tb[2],tb[3]);
    }
    }
    return 0;
}

/* Parse bpe1024.json and build the Qwen-BPE tokenizer data for Hieronymus.
 * The vocab is 97 base pieces + (n_merges) merge pieces. Base pieces:
 *   0 -> "", 1 -> "\n", i (2..96) -> chr(i+30)  (printable ASCII 32..126).
 * Merge i combines pieces[a] and pieces[b] into a new piece (index 97+i).
 * We emit tok_tokens_data (all piece strings) and tok_merges_data (the merges
 * as "A B" strings) in the [u64 len][bytes] format the qwen tokenizer uses. */
static int load_tokenizer_hieronymus(const char *model_dir, model_t *m) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/bpe99t_4096.json", model_dir);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(path, sizeof(path), "%s/bpe1024.json", model_dir);
        f = fopen(path, "rb");
    }
    if (!f) { fprintf(stderr, "ERROR: hieronymus: no bpe99t_4096.json / bpe1024.json\n"); return -1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 0) { fclose(f); return -1; }
    size_t size = (size_t)fsize;
    char *js = (char *)malloc(size + 1);
    if (!js) { fclose(f); return -1; }
    if (fread(js, 1, size, f) != size) { free(js); fclose(f); return -1; }
    js[size] = '\0';
    fclose(f);

    cJSON *root = cJSON_Parse(js);
    free(js);
    if (!root) return -1;
    cJSON *merges_json = cJSON_GetObjectItem(root, "merges");
    int n_merges = merges_json ? cJSON_GetArraySize(merges_json) : 0;
    if (n_merges <= 0) { cJSON_Delete(root); return -1; }
    /* bpe99t format: specials are ids 97..97+n_special-1, merges refer to
     * inner ids (97 = first merge). bpe1024 format: no specials, merges are
     * the whole vocab beyond the 97 base pieces. */
    cJSON *spec_json = cJSON_GetObjectItem(root, "specials");
    int n_special = (spec_json && cJSON_IsArray(spec_json)) ? cJSON_GetArraySize(spec_json) : 0;
    const int BASE = 97;
    const int V = BASE + n_special + n_merges;

    char **piece = (char **)calloc(V, sizeof(char *));
    if (!piece) { cJSON_Delete(root); return -1; }
    piece[0] = strdup("");
    piece[1] = strdup("\n");
    for (int i = 2; i < BASE; i++) {
        char buf[2] = { (char)(i + 30), 0 };
        piece[i] = strdup(buf);
    }
    char **specials = NULL;
    if (n_special > 0) {
        specials = (char **)calloc((size_t)n_special, sizeof(char *));
        for (int i = 0; i < n_special; i++) {
            cJSON *sp = cJSON_GetArrayItem(spec_json, i);
            specials[i] = sp ? strdup(sp->valuestring) : strdup("");
            piece[BASE + i] = specials[i];
        }
    }
    /* Inner piece table: inner id < 97 is the base piece; inner id >= 97 is
     * merge (inner id - 97). Build merges in order. */
    char **ma = (char **)calloc(n_merges, sizeof(char *));
    char **mb = (char **)calloc(n_merges, sizeof(char *));
    if (!ma || !mb) { cJSON_Delete(root); return -1; }
    {
        int idx = 0;
        for (cJSON *me = merges_json->child; me && idx < n_merges;
             me = me->next, idx++) {
            int a = (int)cJSON_GetNumberValue(me->child);
            int b = (int)cJSON_GetNumberValue(me->child->next);
            if (a < 0 || b < 0) continue;
            /* inner piece for id x is piece[x] when x < 97, else the merge
             * result already built at piece[BASE + n_special + (x-97)]. */
            char *pa = (a < BASE) ? piece[a] : piece[BASE + n_special + (a - BASE)];
            char *pb = (b < BASE) ? piece[b] : piece[BASE + n_special + (b - BASE)];
            ma[idx] = pa;
            mb[idx] = pb;
            size_t la = strlen(pa), lb = strlen(pb);
            char *np = (char *)malloc(la + lb + 1);
            memcpy(np, pa, la);
            memcpy(np + la, pb, lb);
            np[la + lb] = '\0';
            piece[BASE + n_special + idx] = np;
        }
    }
    cJSON_Delete(root);

    /* ---- assemble tok_tokens_data: [u64 len][bytes] per piece ---- */
    size_t total = 0;
    for (int i = 0; i < V; i++) total += 8 + strlen(piece[i]);
    char *tok = (char *)malloc(total + 1);
    if (!tok) return -1;
    char *wp = tok;
    for (int i = 0; i < V; i++) {
        uint64_t len = strlen(piece[i]);
        memcpy(wp, &len, 8);
        wp += 8;
        memcpy(wp, piece[i], len);
        wp += len;
    }
    *wp = '\0';
    m->tok_n_tokens = V;
    m->tok_tokens_data = tok;
    if (n_special > 0) {
        int32_t *ty = (int32_t *)calloc((size_t)V, sizeof(int32_t));
        if (ty) {
            for (int i = 0; i < n_special; i++) ty[BASE + i] = 4;
            m->tok_token_type_data = ty;
            m->tok_n_token_type = (uint64_t)V;
        }
    }

    /* ---- assemble tok_merges_data (Hieronymus record format) ----
     * Each merge: [u64 len][u16 LE left_len][left][right]. The left piece may
     * contain spaces (e.g. " i"), so a plain "A B" space-split is ambiguous;
     * the explicit left_len disambiguates. */
    size_t mtot = 0;
    for (int i = 0; i < n_merges; i++) {
        size_t la = strlen(ma[i]), lb = strlen(mb[i]);
        mtot += 8 + 2 + la + lb;   /* len + left_len(u16) + left + right */
    }
    char *mrg = (char *)malloc(mtot + 1);
    if (!mrg) return -1;
    char *mp = mrg;
    for (int i = 0; i < n_merges; i++) {
        size_t la = strlen(ma[i]), lb = strlen(mb[i]);
        uint64_t len = 2 + la + lb;
        memcpy(mp, &len, 8);
        mp += 8;
        uint16_t ll16 = (uint16_t)la;
        memcpy(mp, &ll16, 2);      mp += 2;
        memcpy(mp, ma[i], la);     mp += la;
        memcpy(mp, mb[i], lb);     mp += lb;
    }
    *mp = '\0';
    m->tok_n_merges = n_merges;
    m->tok_merges_data = mrg;

    /* BOS/EOS: Hieronymus uses token 1 ("\n") as the end-of-answer / newline
     * marker (the reference stops when the sampled id <= 1). */
    m->tok_bos_id = 1;
    m->tok_eos_id = 1;
    m->tok_space_marker = 2;   /* token 2 is " " */

    /* free piece strings */
    for (int i = 0; i < V; i++) { free(piece[i]); }
    free(piece); free(ma); free(mb);
    return 0;
}

/* Map the Daughter (EIM1) tensors. All F32, all mmap'd in place (no copies):
 * the forward keeps raw pointers and transposes the embedding tables into
 * daughter_state at first use. The pointer head (position.{heads}) is stored
 * at layer[n_layers] -- daughter_weights_t.layer has 8 slots, layers+1 <= 8
 * is validated here. */
static int map_tensors_daughter(st_state_t *st, model_t *m) {
    model_config_t *cfg = &m->config;
    model_weights_t *w = &m->weights;
    daughter_weights_t *dw = &w->daughter;
    char name[512];
    int type;

    if (cfg->n_layers + 1 > 8) {
        fprintf(stderr, "ERROR: daughter: %d layers + pointer head exceeds capacity\n",
                cfg->n_layers);
        return -1;
    }

    dw->input_word     = find_tensor(st, "input.word", &type);
    dw->type_input_word = type;
    dw->input_meaning  = find_tensor(st, "input.meaning", &type);
    dw->type_input_meaning = type;
    dw->output_word    = find_tensor(st, "output.word", &type);
    dw->type_output_word = type;
    dw->output_meaning = find_tensor(st, "output.meaning", &type);
    dw->type_output_meaning = type;
    dw->descriptors    = find_tensor(st, "descriptors", &type);
    dw->type_descriptors = type;
    dw->bias           = find_tensor(st, "bias", &type);
    dw->type_bias      = type;

    if (!dw->input_word || !dw->input_meaning || !dw->output_word ||
        !dw->output_meaning || !dw->descriptors || !dw->bias) {
        fprintf(stderr, "ERROR: daughter: missing embedding/output tensors\n");
        return -1;
    }

    for (int l = 0; l <= cfg->n_layers; l++) {
        daughter_layer_t *dl = &dw->layer[l];
        if (l < cfg->n_layers) {
            snprintf(name, sizeof(name), "layers.%d.first", l);
            dl->f1 = find_tensor(st, name, &type); dl->type_f1 = type;
            snprintf(name, sizeof(name), "layers.%d.second", l);
            dl->f2 = find_tensor(st, name, &type); dl->type_f2 = type;
        } else {
            dl->f1 = NULL; dl->type_f1 = GGUF_TYPE_F32;
            dl->f2 = NULL; dl->type_f2 = GGUF_TYPE_F32;
        }
        for (int h = 0; h < cfg->n_heads; h++) {
            snprintf(name, sizeof(name), "layers.%d.heads.%d.q", l, h);
            dl->q[h] = find_tensor(st, name, &type); dl->type_q[h] = type;
            snprintf(name, sizeof(name), "layers.%d.heads.%d.k", l, h);
            dl->k[h] = find_tensor(st, name, &type); dl->type_k[h] = type;
            snprintf(name, sizeof(name), "layers.%d.heads.%d.v", l, h);
            dl->v[h] = find_tensor(st, name, &type); dl->type_v[h] = type;
            snprintf(name, sizeof(name), "layers.%d.heads.%d.o", l, h);
            dl->o[h] = find_tensor(st, name, &type); dl->type_o[h] = type;
        }
        if (l < cfg->n_layers &&
            (!dl->q[0] || !dl->k[0] || !dl->v[0] || !dl->o[0] ||
             !dl->q[1] || !dl->k[1] || !dl->v[1] || !dl->o[1] || !dl->f1 || !dl->f2)) {
            fprintf(stderr, "ERROR: daughter: layer %d is missing tensors\n", l);
            return -1;
        }
    }
    /* pointer head: top-level "pointer.q"/"pointer.k" (the reference never
 * projects v/o for it), stored at layer[n_layers] slot 0. */
    {
        daughter_layer_t *pl = &dw->layer[cfg->n_layers];
        pl->q[0] = find_tensor(st, "pointer.q", &type); pl->type_q[0] = type;
        pl->k[0] = find_tensor(st, "pointer.k", &type); pl->type_k[0] = type;
        if (!pl->q[0] || !pl->k[0]) {
            fprintf(stderr, "ERROR: daughter: pointer head tensors missing\n");
            return -1;
        }
    }
    for (int i = 0; i < cfg->n_heads + 1; i++) {
        snprintf(name, sizeof(name), "position.%d", i);
        dw->pos[i] = find_tensor(st, name, &type);
        dw->type_pos[i] = type;
        if (!dw->pos[i]) {
            fprintf(stderr, "ERROR: daughter: position.%d missing\n", i);
            return -1;
        }
    }
    return 0;
}

/* Build the char-level tokenizer from the "vocab" array in config.json:
 * tok_tokens_data holds [u64 len][bytes] per entry (the format the qwen
 * tokenizer parses), one entry per vocab character. Encoding is a plain
 * per-codepoint vocab lookup (qwen_tokenize char_vocab mode); there are no
 * merges, no BOS/EOS, and token 1 is the unknown-character slot. */
static int load_tokenizer_daughter(const char *model_dir, model_t *m) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: daughter: no config.json\n"); return -1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize < 0) { fclose(f); return -1; }
    size_t size = (size_t)fsize;
    char *js = (char *)malloc(size + 1);
    if (!js) { fclose(f); return -1; }
    if (fread(js, 1, size, f) != size) { free(js); fclose(f); return -1; }
    js[size] = '\0';
    fclose(f);

    cJSON *root = cJSON_Parse(js);
    free(js);
    if (!root) { fprintf(stderr, "ERROR: daughter: bad config.json\n"); return -1; }
    cJSON *vocab = cJSON_GetObjectItem(root, "vocab");
    int V = (vocab && cJSON_IsArray(vocab)) ? cJSON_GetArraySize(vocab) : 0;
    if (V <= 0) { cJSON_Delete(root); return -1; }

    size_t total = 0;
    for (int i = 0; i < V; i++) {
        cJSON *it = cJSON_GetArrayItem(vocab, i);
        const char *s = (it && cJSON_IsString(it)) ? it->valuestring : "";
        total += 8 + strlen(s);
    }
    char *tok = (char *)malloc(total + 1);
    if (!tok) { cJSON_Delete(root); return -1; }
    char *wp = tok;
    for (int i = 0; i < V; i++) {
        cJSON *it = cJSON_GetArrayItem(vocab, i);
        const char *s = (it && cJSON_IsString(it)) ? it->valuestring : "";
        size_t len = strlen(s);
        uint64_t l64 = (uint64_t)len;
        memcpy(wp, &l64, 8); wp += 8;
        memcpy(wp, s, len);  wp += len;
    }
    *wp = '\0';
    cJSON_Delete(root);

    m->tok_tokens_data = tok;
    m->tok_n_tokens = (uint64_t)V;
    m->tok_bos_id = 0;   /* "~" (poem start); tok_add_bos stays 0 */
    m->tok_eos_id = (uint32_t)-1;  /* no EOS: the reference sampler only stops
                                    * at the token budget, and bans the
                                    * unknown-char slot (id 1) in the forward */
    m->tok_space_marker = 0;
    m->tok_unknown_model = 0;
    return 0;
}

int model_load_safetensors(model_t *m, const char *model_dir, int max_seq_len, kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
                           int k_cache_hadamard, int v_cache_hadamard, int n_threads) {
    memset(m, 0, sizeof(*m));
    st_state_t st;

    /* memset() above zeroes rope_freq_scale, which would otherwise multiply
     * every RoPE angle by 0.0 and silently zero out all positional info.
     * Safetensors configs don't carry YaRN/LongRoPE metadata today, so set
     * the same "vanilla RoPE, no-op scaling" defaults parse_gguf() uses;
     * load_config_safetensors() may still override rope_freq_base/rope_dim. */
    m->config.rope_scaling_type = 1;      /* linear (no-op at scale=1.0) */
    m->config.rope_freq_scale = 1.0f;
    m->config.rope_attn_factor = 1.0f;
    m->config.rope_beta_fast = 32.0f;
    m->config.rope_beta_slow = 1.0f;
    m->config.rope_ext_factor = -1.0f;    /* unset */
    m->config.rope_yarn_attn_factor = 1.0f;

    if (load_config_safetensors(model_dir, &m->config) != 0) return -1;
    m->config.max_seq_len = max_seq_len > 0 ? max_seq_len : 4096;
    if (m->config.is_daughter) {
        /* Daughter: the forward slides a period-sized window internally and
         * ignores pos, so never let a small -c clamp generation (the
         * model_forward_range pos>=max_seq_len guard would kill it). The
         * KV-cache cost is nil (2 layers x 128-dim), so keep the requested
         * size but never below the period. */
        if (m->config.max_seq_len < m->config.daughter_period)
            m->config.max_seq_len = m->config.daughter_period;
    }
    if (m->config.rope_ctx_orig == 0) m->config.rope_ctx_orig = (uint32_t)m->config.max_seq_len;

    /* CLI rope-scaling overrides apply here too, same as the GGUF path. */
    apply_rope_cli_overrides(&m->config);


    if (load_safetensors_files(model_dir, &st) != 0) return -1;

    if (m->config.is_hieronymus) {
        /* Hieronymus: load the n-gram engram table as a second file, then map
         * the custom tensors. */
        if (access(model_dir, F_OK) == 0) {
            char epath[4096];
            snprintf(epath, sizeof(epath), "%s/engram.safetensors", model_dir);
            if (access(epath, F_OK) == 0)
                load_extra_safetensors(model_dir, "engram.safetensors", &st);
        }
        if (map_tensors_hieronymus(&st, m) != 0) return -1;
        m->from_safetensors = 1;
        if (allocate_run_state(m, kv_type_k, kv_type_v, k_cache_hadamard,
                               v_cache_hadamard, n_threads) != 0) return -1;
        if (load_tokenizer_hieronymus(model_dir, m) != 0) return -1;
        m->mmap_addr = malloc(sizeof(st_state_t));
        if (!m->mmap_addr) return -1;
        memcpy(m->mmap_addr, &st, sizeof(st_state_t));
        return 0;
    }

    if (m->config.is_daughter) {
        if (map_tensors_daughter(&st, m) != 0) return -1;
        m->from_safetensors = 1;
        /* output_norm is dereferenced unconditionally by
         * allocate_run_state (dequantize + the safetensors +1.0f norm
         * bias); daughter has no final norm gain, so point it at the
         * descriptors tensor (any F32 tensor of >= n_embd floats does --
         * the state copy is discarded by the daughter forward). */
        if (!m->weights.output_norm) {
            m->weights.output_norm = m->weights.daughter.descriptors;
            m->weights.type_output_norm = m->weights.daughter.type_descriptors;
        }
        if (allocate_run_state(m, kv_type_k, kv_type_v, k_cache_hadamard,
                               v_cache_hadamard, n_threads) != 0) return -1;
        if (load_tokenizer_daughter(model_dir, m) != 0) return -1;
        m->mmap_addr = malloc(sizeof(st_state_t));
        if (!m->mmap_addr) return -1;
        memcpy(m->mmap_addr, &st, sizeof(st_state_t));
        return 0;
    }

    if (map_tensors_safetensors(&st, m) != 0) return -1;

    /* Validate */
    layer_weights_t *lw = &m->weights.layers[0];
    if (m->config.has_ssm) {
        if (!lw->attn_qkv || !lw->attn_gate_ssm || !lw->ssm_a || !lw->ssm_alpha ||
            !lw->ssm_beta || !lw->ssm_conv1d || !lw->ssm_dt || !lw->ssm_norm || !lw->ssm_out) {
            fprintf(stderr, "ERROR: SSM model is missing required tensors\n");
            return -1;
        }
    } else {
        if (!lw->attn_q || !lw->attn_k || !lw->attn_v || !lw->attn_output) {
            fprintf(stderr, "ERROR: model is missing required attention tensors\n");
            return -1;
        }
    }

    m->from_safetensors = 1;
    if (allocate_run_state(m, kv_type_k, kv_type_v, k_cache_hadamard, v_cache_hadamard, n_threads) != 0) return -1;
    if (load_tokenizer_safetensors(model_dir, m) != 0) return -1;

    m->mmap_addr = malloc(sizeof(st_state_t));
    if (!m->mmap_addr) return -1;
    memcpy(m->mmap_addr, &st, sizeof(st_state_t));

    return 0;
}
