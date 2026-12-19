#import <Accelerate/Accelerate.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "whisperx_native.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr int kSampleRate = 16000;
constexpr int kChunkSamples = 160000; // 10.0s @ 16 kHz
constexpr int kSegFrames = 589;
constexpr int kPowersetClasses = 7;
constexpr int kLocalSpeakers = 3;
constexpr int kFBankBins = 80;
constexpr int kFBankFrames = 998;
constexpr int kEmbDim = 256;
constexpr int kPldaDim = 128;
constexpr int kMaxBatch = 32;

constexpr double kFrameStepSec = 270.0 / 16000.0;        // 0.016875s
constexpr double kReceptiveStartSec = 0.03096875;        // pyannote segmentation-3.0

inline void write_err(char* buf, size_t len, const std::string& msg) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg.c_str());
}

inline std::string ns_error_str(NSError* err) {
    if (!err) return "unknown CoreML error";
    return std::string([[err localizedDescription] UTF8String] ?: "unknown CoreML error");
}

bool parse_json_tensor(NSDictionary* tensors, NSString* key, size_t expected_count,
                       std::vector<float>& out, std::string& err) {
    NSDictionary* entry = tensors[key];
    if (![entry isKindOfClass:[NSDictionary class]]) {
        err = std::string("missing tensor key: ") + [key UTF8String];
        return false;
    }
    NSString* b64 = entry[@"data_base64"];
    if (![b64 isKindOfClass:[NSString class]]) {
        err = std::string("missing data_base64 for tensor: ") + [key UTF8String];
        return false;
    }
    NSData* raw = [[NSData alloc] initWithBase64EncodedString:b64 options:0];
    if (!raw || raw.length != expected_count * sizeof(float)) {
        err = std::string("unexpected byte length for tensor: ") + [key UTF8String];
        return false;
    }
    out.resize(expected_count);
    std::memcpy(out.data(), raw.bytes, raw.length);
    return true;
}

bool load_plda_json_files(
    NSString* dirPath,
    std::vector<float>& mean1,
    std::vector<float>& lda,
    std::vector<float>& mean2,
    std::vector<float>& mu,
    std::vector<float>& tr,
    std::vector<float>& psi,
    std::string& err
) {
    auto load_dict = [&](NSString* filename) -> NSDictionary* {
        NSString* path = [dirPath stringByAppendingPathComponent:filename];
        NSData* data = [NSData dataWithContentsOfFile:path];
        if (!data) {
            err = std::string("failed to read ") + [path UTF8String];
            return nil;
        }
        NSError* jsonErr = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jsonErr];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            err = std::string("failed to parse JSON ") + [path UTF8String] + ": " + ns_error_str(jsonErr);
            return nil;
        }
        return (NSDictionary*)obj;
    };

    NSDictionary* xvec = load_dict(@"xvector-transform.json");
    if (!xvec) return false;
    NSDictionary* plda = load_dict(@"plda-parameters.json");
    if (!plda) return false;

    NSDictionary* x_tensors = xvec[@"tensors"];
    NSDictionary* p_tensors = plda[@"tensors"];
    if (![x_tensors isKindOfClass:[NSDictionary class]] ||
        ![p_tensors isKindOfClass:[NSDictionary class]]) {
        err = "invalid tensors section in PLDA JSON";
        return false;
    }

    if (!parse_json_tensor(x_tensors, @"mean1", kEmbDim, mean1, err)) return false;
    if (!parse_json_tensor(x_tensors, @"lda", kEmbDim * kPldaDim, lda, err)) return false;
    if (!parse_json_tensor(x_tensors, @"mean2", kPldaDim, mean2, err)) return false;
    if (!parse_json_tensor(p_tensors, @"mu", kPldaDim, mu, err)) return false;
    if (!parse_json_tensor(p_tensors, @"tr", kPldaDim * kPldaDim, tr, err)) return false;
    if (!parse_json_tensor(p_tensors, @"psi", kPldaDim, psi, err)) return false;
    return true;
}

// Copy a 2D [D0, D1] Float32 MLMultiArray honoring arbitrary CoreML strides.
void copy_multiarray_2d(MLMultiArray* arr, int d0, int d1, float* dst) {
    const float* src = static_cast<const float*>(arr.dataPointer);
    const NSInteger s0 = arr.strides[0].integerValue;
    const NSInteger s1 = arr.strides[1].integerValue;
    if (s1 == 1 && s0 == d1) {
        std::memcpy(dst, src, static_cast<size_t>(d0) * static_cast<size_t>(d1) * sizeof(float));
        return;
    }
    for (int i = 0; i < d0; ++i) {
        const float* row = src + i * s0;
        float* out_row = dst + static_cast<size_t>(i) * d1;
        if (s1 == 1) {
            std::memcpy(out_row, row, static_cast<size_t>(d1) * sizeof(float));
        } else {
            for (int j = 0; j < d1; ++j) {
                out_row[j] = row[j * s1];
            }
        }
    }
}

// Copy a 3D [D0, D1, D2] Float32 MLMultiArray honoring arbitrary CoreML strides.
void copy_multiarray_3d(MLMultiArray* arr, int d0, int d1, int d2, float* dst) {
    const float* src = static_cast<const float*>(arr.dataPointer);
    const NSInteger s0 = arr.strides[0].integerValue;
    const NSInteger s1 = arr.strides[1].integerValue;
    const NSInteger s2 = arr.strides[2].integerValue;
    if (s2 == 1 && s1 == d2 && s0 == d1 * d2) {
        std::memcpy(dst, src,
                    static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2) * sizeof(float));
        return;
    }
    for (int i = 0; i < d0; ++i) {
        for (int j = 0; j < d1; ++j) {
            const float* row = src + i * s0 + j * s1;
            float* out_row = dst + (static_cast<size_t>(i) * d1 + j) * d2;
            if (s2 == 1) {
                std::memcpy(out_row, row, static_cast<size_t>(d2) * sizeof(float));
            } else {
                for (int k = 0; k < d2; ++k) {
                    out_row[k] = row[k * s2];
                }
            }
        }
    }
}

// Copy a 4D [D0, D1, D2, D3] Float32 MLMultiArray honoring arbitrary CoreML strides.
void copy_multiarray_4d(MLMultiArray* arr, int d0, int d1, int d2, int d3, float* dst) {
    const float* src = static_cast<const float*>(arr.dataPointer);
    const NSInteger s0 = arr.strides[0].integerValue;
    const NSInteger s1 = arr.strides[1].integerValue;
    const NSInteger s2 = arr.strides[2].integerValue;
    const NSInteger s3 = arr.strides[3].integerValue;
    if (s3 == 1 && s2 == d3 && s1 == d2 * d3 && s0 == d1 * d2 * d3) {
        std::memcpy(dst, src,
                    static_cast<size_t>(d0) * d1 * d2 * d3 * sizeof(float));
        return;
    }
    for (int i = 0; i < d0; ++i) {
        for (int j = 0; j < d1; ++j) {
            for (int k = 0; k < d2; ++k) {
                const float* row = src + i * s0 + j * s1 + k * s2;
                float* out_row = dst + ((static_cast<size_t>(i) * d1 + j) * d2 + k) * d3;
                if (s3 == 1) {
                    std::memcpy(out_row, row, static_cast<size_t>(d3) * sizeof(float));
                } else {
                    for (int l = 0; l < d3; ++l) {
                        out_row[l] = row[l * s3];
                    }
                }
            }
        }
    }
}

// Fill a 3D [padded_B, 1, 160000] Float32 MLMultiArray honoring CoreML strides;
// tail slots [B .. padded_B - 1] are zero-filled so CoreML sees one fixed shape.
void fill_audio_multiarray(MLMultiArray* arr, int B, int padded_B, const float* audio, size_t n_samples,
                           const std::vector<size_t>& win_starts, size_t base_idx) {
    float* dst = static_cast<float*>(arr.dataPointer);
    const NSInteger s0 = arr.strides[0].integerValue;
    const NSInteger s2 = arr.strides[2].integerValue;
    for (int b = 0; b < padded_B; ++b) {
        float* row = dst + b * s0;
        if (b >= B) {
            if (s2 == 1) {
                std::memset(row, 0, static_cast<size_t>(kChunkSamples) * sizeof(float));
            } else {
                for (size_t i = 0; i < static_cast<size_t>(kChunkSamples); ++i) row[i * s2] = 0.0f;
            }
            continue;
        }
        const size_t start = win_starts[base_idx + static_cast<size_t>(b)];
        const size_t avail = (start < n_samples) ? std::min<size_t>(kChunkSamples, n_samples - start) : 0;
        if (s2 == 1) {
            if (avail > 0) {
                std::memcpy(row, audio + start, avail * sizeof(float));
            }
            if (avail < static_cast<size_t>(kChunkSamples)) {
                std::memset(row + avail, 0, (static_cast<size_t>(kChunkSamples) - avail) * sizeof(float));
            }
        } else {
            for (size_t i = 0; i < avail; ++i) row[i * s2] = audio[start + i];
            for (size_t i = avail; i < static_cast<size_t>(kChunkSamples); ++i) row[i * s2] = 0.0f;
        }
    }
}

struct Turn {
    float start;
    float end;
    int32_t speaker;
};

} // namespace

struct WxDiarizer {
    MLModel* seg_model = nil;
    MLModel* fbank_model = nil;
    MLModel* emb_model = nil;
    MLModel* plda_rho_model = nil; // optional, used by wx_diarizer_run_plda_coreml test helper

    std::vector<float> mean1;
    std::vector<float> lda;
    std::vector<float> mean2;
    std::vector<float> mu;
    std::vector<float> tr;
    std::vector<float> psi;
};

extern "C" int wx_load_audio_mono(
    const char* path,
    int target_sr,
    float** out_samples,
    size_t* out_len
) {
    if (!path || target_sr <= 0 || !out_samples || !out_len) {
        return 0;
    }
    *out_samples = nullptr;
    *out_len = 0;

    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:path];
        if (!nsPath) return 0;
        NSURL* url = [NSURL fileURLWithPath:nsPath];

        ExtAudioFileRef extFile = nullptr;
        OSStatus status = ExtAudioFileOpenURL((__bridge CFURLRef)url, &extFile);
        if (status != noErr || !extFile) {
            return 0;
        }

        AudioStreamBasicDescription fileFmt = {};
        UInt32 propSize = sizeof(fileFmt);
        status = ExtAudioFileGetProperty(extFile, kExtAudioFileProperty_FileDataFormat, &propSize, &fileFmt);
        if (status != noErr || fileFmt.mSampleRate <= 0.0) {
            ExtAudioFileDispose(extFile);
            return 0;
        }

        SInt64 fileFrames = 0;
        propSize = sizeof(fileFrames);
        ExtAudioFileGetProperty(extFile, kExtAudioFileProperty_FileLengthFrames, &propSize, &fileFrames);

        AudioStreamBasicDescription clientFmt = {};
        clientFmt.mSampleRate = static_cast<Float64>(target_sr);
        clientFmt.mFormatID = kAudioFormatLinearPCM;
        clientFmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
        clientFmt.mBitsPerChannel = 32;
        clientFmt.mChannelsPerFrame = 1;
        clientFmt.mFramesPerPacket = 1;
        clientFmt.mBytesPerFrame = sizeof(float);
        clientFmt.mBytesPerPacket = sizeof(float);

        status = ExtAudioFileSetProperty(extFile, kExtAudioFileProperty_ClientDataFormat, sizeof(clientFmt), &clientFmt);
        if (status != noErr) {
            ExtAudioFileDispose(extFile);
            return 0;
        }

        // Request highest-quality sample rate conversion when resampling.
        AudioConverterRef converter = nullptr;
        propSize = sizeof(converter);
        if (ExtAudioFileGetProperty(extFile, kExtAudioFileProperty_AudioConverter, &propSize, &converter) == noErr && converter) {
            UInt32 quality = kAudioConverterQuality_Max;
            AudioConverterSetProperty(converter, kAudioConverterSampleRateConverterQuality, sizeof(quality), &quality);
        }

        size_t est_frames = (fileFrames > 0)
            ? static_cast<size_t>(std::ceil(static_cast<double>(fileFrames) * (static_cast<double>(target_sr) / fileFmt.mSampleRate))) + 4096
            : 65536;

        std::vector<float> samples;
        samples.reserve(est_frames);

        constexpr UInt32 kReadFrames = 65536;
        std::vector<float> chunk(kReadFrames);

        while (true) {
            AudioBufferList abl = {};
            abl.mNumberBuffers = 1;
            abl.mBuffers[0].mNumberChannels = 1;
            abl.mBuffers[0].mDataByteSize = kReadFrames * sizeof(float);
            abl.mBuffers[0].mData = chunk.data();

            UInt32 numFrames = kReadFrames;
            status = ExtAudioFileRead(extFile, &numFrames, &abl);
            if (status != noErr) {
                ExtAudioFileDispose(extFile);
                return 0;
            }
            if (numFrames == 0) {
                break;
            }
            samples.insert(samples.end(), chunk.begin(), chunk.begin() + numFrames);
        }

        ExtAudioFileDispose(extFile);

        float* buf = static_cast<float*>(std::malloc(samples.size() * sizeof(float)));
        if (!buf && !samples.empty()) {
            return 0;
        }
        if (!samples.empty()) {
            std::memcpy(buf, samples.data(), samples.size() * sizeof(float));
        }
        *out_samples = buf;
        *out_len = samples.size();
        return 1;
    }
}

extern "C" WxDiarizer* wx_diarizer_create(
    const char* model_dir,
    char* err_buf,
    size_t err_buf_len
) {
    if (!model_dir) {
        write_err(err_buf, err_buf_len, "model_dir is NULL");
        return nullptr;
    }

    @autoreleasepool {
        NSString* dirPath = [NSString stringWithUTF8String:model_dir];
        if (!dirPath) {
            write_err(err_buf, err_buf_len, "invalid UTF-8 model_dir");
            return nullptr;
        }

        auto load_model = [&](NSString* name, MLComputeUnits units, bool required) -> MLModel* {
            NSString* path = [dirPath stringByAppendingPathComponent:name];
            if (![[NSFileManager defaultManager] fileExistsAtPath:path]) {
                if (required) {
                    write_err(err_buf, err_buf_len,
                              std::string("missing CoreML model: ") + [path UTF8String]);
                }
                return nil;
            }
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = units;
            NSError* err = nil;
            NSURL* url = [NSURL fileURLWithPath:path];
            MLModel* model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
            if (!model && required) {
                write_err(err_buf, err_buf_len,
                          std::string("failed to load ") + [name UTF8String] + ": " + ns_error_str(err));
            }
            return model;
        };

        WxDiarizer* handle = new WxDiarizer();
        handle->seg_model = load_model(@"Segmentation.mlmodelc", MLComputeUnitsCPUAndNeuralEngine, true);
        if (!handle->seg_model) {
            delete handle;
            return nullptr;
        }
        handle->fbank_model = load_model(@"FBank.mlmodelc", MLComputeUnitsCPUOnly, true);
        if (!handle->fbank_model) {
            delete handle;
            return nullptr;
        }
        handle->emb_model = load_model(@"Embedding.mlmodelc", MLComputeUnitsCPUAndNeuralEngine, true);
        if (!handle->emb_model) {
            delete handle;
            return nullptr;
        }
        handle->plda_rho_model = load_model(@"PldaRho.mlmodelc", MLComputeUnitsCPUOnly, false);

        std::string json_err;
        if (!load_plda_json_files(dirPath, handle->mean1, handle->lda, handle->mean2,
                                  handle->mu, handle->tr, handle->psi, json_err)) {
            write_err(err_buf, err_buf_len, json_err);
            delete handle;
            return nullptr;
        }

        return handle;
    }
}

extern "C" void wx_diarizer_destroy(WxDiarizer* handle) {
    if (!handle) return;
    @autoreleasepool {
        handle->seg_model = nil;
        handle->fbank_model = nil;
        handle->emb_model = nil;
        handle->plda_rho_model = nil;
        delete handle;
    }
}

extern "C" int wx_diarizer_run_plda_coreml(
    WxDiarizer* handle,
    const float* embeddings,
    int N,
    float* out_rho,
    char* err_buf,
    size_t err_buf_len
) {
    if (!handle || !handle->plda_rho_model || !embeddings || N <= 0 || !out_rho) {
        write_err(err_buf, err_buf_len, "PldaRho.mlmodelc not loaded or invalid args");
        return 0;
    }

    @autoreleasepool {
        int offset = 0;
        while (offset < N) {
            @autoreleasepool {
                int B = std::min(kMaxBatch, N - offset);
                NSError* err = nil;
                MLMultiArray* inArr = [[MLMultiArray alloc] initWithShape:@[@(B), @(kEmbDim)]
                                                                 dataType:MLMultiArrayDataTypeFloat32
                                                                    error:&err];
                if (!inArr) {
                    write_err(err_buf, err_buf_len, "alloc PldaRho input failed: " + ns_error_str(err));
                    return 0;
                }
                float* dst = static_cast<float*>(inArr.dataPointer);
                NSInteger s0 = inArr.strides[0].integerValue;
                NSInteger s1 = inArr.strides[1].integerValue;
                for (int b = 0; b < B; ++b) {
                    const float* src = embeddings + static_cast<size_t>(offset + b) * kEmbDim;
                    if (s1 == 1) {
                        std::memcpy(dst + b * s0, src, kEmbDim * sizeof(float));
                    } else {
                        for (int d = 0; d < kEmbDim; ++d) dst[b * s0 + d * s1] = src[d];
                    }
                }
                MLDictionaryFeatureProvider* feat =
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"embeddings": inArr} error:&err];
                if (!feat) {
                    write_err(err_buf, err_buf_len, "PldaRho feature provider failed: " + ns_error_str(err));
                    return 0;
                }
                id<MLFeatureProvider> pred = [handle->plda_rho_model predictionFromFeatures:feat error:&err];
                if (!pred) {
                    write_err(err_buf, err_buf_len, "PldaRho prediction failed: " + ns_error_str(err));
                    return 0;
                }
                MLMultiArray* rhoArr = [pred featureValueForName:@"rho"].multiArrayValue;
                if (!rhoArr) {
                    write_err(err_buf, err_buf_len, "missing rho output");
                    return 0;
                }
                copy_multiarray_2d(rhoArr, B, kPldaDim, out_rho + static_cast<size_t>(offset) * kPldaDim);
                offset += B;
            }
        }
        return 1;
    }
}

extern "C" int wx_diarizer_run(
    WxDiarizer* handle,
    const float* audio_16k,
    size_t n_samples,
    int min_speakers,
    int max_speakers,
    float ahc_threshold,
    float fa,
    float fb,
    float distinct_cos_floor,
    int min_cameo_windows,
    float step_seconds,
    float** out_starts,
    float** out_ends,
    int32_t** out_speakers,
    size_t* out_count,
    char* err_buf,
    size_t err_buf_len
) {
    if (!handle || !audio_16k || !out_starts || !out_ends || !out_speakers || !out_count) {
        write_err(err_buf, err_buf_len, "invalid arguments to wx_diarizer_run");
        return 0;
    }
    *out_starts = nullptr;
    *out_ends = nullptr;
    *out_speakers = nullptr;
    *out_count = 0;

    if (n_samples < 1600) { // < 0.1s
        return 1;
    }

    const double total_duration = static_cast<double>(n_samples) / static_cast<double>(kSampleRate);
    const size_t step_samples = std::max<size_t>(
        1600, static_cast<size_t>(std::llround(static_cast<double>(step_seconds) * kSampleRate)));

    // 1. Build sliding-window start sample indices covering the entire recording.
    std::vector<size_t> win_starts;
    if (n_samples <= static_cast<size_t>(kChunkSamples)) {
        win_starts.push_back(0);
    } else {
        for (size_t pos = 0; pos + static_cast<size_t>(kChunkSamples) <= n_samples; pos += step_samples) {
            win_starts.push_back(pos);
        }
        size_t last_needed = n_samples - static_cast<size_t>(kChunkSamples);
        if (win_starts.empty() || win_starts.back() < last_needed) {
            win_starts.push_back(last_needed);
        }
    }
    const size_t W = win_starts.size();

    // Pre-filter completely silent / VAD-zeroed windows before CoreML Segmentation.
    std::vector<size_t> nonsilent_windows;
    nonsilent_windows.reserve(W);
    for (size_t w = 0; w < W; ++w) {
        const size_t st = win_starts[w];
        const size_t avail = (st < n_samples) ? std::min<size_t>(kChunkSamples, n_samples - st) : 0;
        if (avail == 0) continue;
        float energy = 0.0f;
        vDSP_svesq(audio_16k + st, 1, &energy, static_cast<vDSP_Length>(avail));
        float rms = std::sqrt(energy / static_cast<float>(avail));
        if (rms >= 1e-5f) {
            nonsilent_windows.push_back(w);
        }
    }
    if (nonsilent_windows.empty()) {
        return 1;
    }

    // 2. Run Segmentation.mlmodelc on ANE in batches of up to 32 (non-silent windows only).
    // Store per-window marginal speaker probabilities [W, 589, 3] and clean single-speaker
    // weights [W, 3, 589] plus active counts.
    std::vector<float> win_probs(W * kSegFrames * kLocalSpeakers, 0.0f);
    std::vector<uint8_t> win_clean_mask(W * kLocalSpeakers * kSegFrames, 0);
    std::vector<int32_t> win_clean_cnt(W * kLocalSpeakers, 0);
    std::vector<int32_t> win_active_cnt(W * kLocalSpeakers, 0);
    std::vector<uint8_t> win_has_speech(W, 0);

    constexpr int kMinCleanFrames = 15;  // ~0.25s clean speech for clustering
    constexpr int kMinActiveFrames = 15; // ~0.25s total speech for fallback assignment

    @autoreleasepool {
        std::vector<float> batch_lp(static_cast<size_t>(kMaxBatch) * kSegFrames * kPowersetClasses);

        NSError* err = nil;
        MLMultiArray* segAudioArr = [[MLMultiArray alloc] initWithShape:@[@(kMaxBatch), @(1), @(kChunkSamples)]
                                                               dataType:MLMultiArrayDataTypeFloat32
                                                                  error:&err];
        if (!segAudioArr) {
            write_err(err_buf, err_buf_len, "alloc Segmentation audio failed: " + ns_error_str(err));
            return 0;
        }
        MLDictionaryFeatureProvider* segFeat =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"audio": segAudioArr} error:&err];
        if (!segFeat) {
            write_err(err_buf, err_buf_len, "Segmentation feature provider failed: " + ns_error_str(err));
            return 0;
        }

        for (size_t ns_base = 0; ns_base < nonsilent_windows.size(); ns_base += kMaxBatch) {
            @autoreleasepool {
                int B = static_cast<int>(std::min<size_t>(kMaxBatch, nonsilent_windows.size() - ns_base));
                std::vector<size_t> batch_starts(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) {
                    batch_starts[static_cast<size_t>(b)] = win_starts[nonsilent_windows[ns_base + b]];
                }
                fill_audio_multiarray(segAudioArr, B, kMaxBatch, audio_16k, n_samples, batch_starts, 0);

                id<MLFeatureProvider> pred = [handle->seg_model predictionFromFeatures:segFeat error:&err];
                if (!pred) {
                    write_err(err_buf, err_buf_len, "Segmentation prediction failed: " + ns_error_str(err));
                    return 0;
                }
                MLMultiArray* lpArr = [pred featureValueForName:@"log_probs"].multiArrayValue;
                if (!lpArr) {
                    write_err(err_buf, err_buf_len, "missing log_probs output");
                    return 0;
                }
                copy_multiarray_3d(lpArr, B, kSegFrames, kPowersetClasses, batch_lp.data());

                // Decode 7-class powerset: 0:empty, 1:{0}, 2:{1}, 3:{2}, 4:{0,1}, 5:{0,2}, 6:{1,2}
                for (int b = 0; b < B; ++b) {
                    const size_t w = nonsilent_windows[ns_base + static_cast<size_t>(b)];
                    for (int f = 0; f < kSegFrames; ++f) {
                        const float* lp = batch_lp.data() + (static_cast<size_t>(b) * kSegFrames + f) * kPowersetClasses;
                        int argmax_c = 0;
                        float max_lp = lp[0];
                        for (int c = 1; c < kPowersetClasses; ++c) {
                            if (lp[c] > max_lp) {
                                max_lp = lp[c];
                                argmax_c = c;
                            }
                        }
                        float p[kPowersetClasses];
                        float psum = 0.0f;
                        for (int c = 0; c < kPowersetClasses; ++c) {
                            p[c] = std::exp(lp[c] - max_lp);
                            psum += p[c];
                        }
                        float inv_p = 1.0f / std::max(psum, 1e-12f);
                        for (int c = 0; c < kPowersetClasses; ++c) p[c] *= inv_p;

                        const float a0 = p[1] + p[4] + p[5];
                        const float a1 = p[2] + p[4] + p[6];
                        const float a2 = p[3] + p[5] + p[6];
                        float* dst_p = win_probs.data() + (w * kSegFrames + f) * kLocalSpeakers;
                        dst_p[0] = a0;
                        dst_p[1] = a1;
                        dst_p[2] = a2;

                        if (a0 >= 0.5f) win_active_cnt[w * kLocalSpeakers + 0] += 1;
                        if (a1 >= 0.5f) win_active_cnt[w * kLocalSpeakers + 1] += 1;
                        if (a2 >= 0.5f) win_active_cnt[w * kLocalSpeakers + 2] += 1;

                        if (argmax_c >= 1 && argmax_c <= 3) {
                            int spk = argmax_c - 1;
                            win_clean_mask[(w * kLocalSpeakers + spk) * kSegFrames + f] = 1;
                            win_clean_cnt[w * kLocalSpeakers + spk] += 1;
                        }
                    }
                    for (int s = 0; s < kLocalSpeakers; ++s) {
                        if (win_clean_cnt[w * kLocalSpeakers + s] >= kMinCleanFrames ||
                            win_active_cnt[w * kLocalSpeakers + s] >= kMinActiveFrames) {
                            win_has_speech[w] = 1;
                        }
                    }
                }
            }
        }

        // 3. Extract WeSpeaker embeddings via FBank (CPU) + Embedding (ANE) ONLY for active windows.
        std::vector<size_t> active_windows;
        active_windows.reserve(W);
        for (size_t w = 0; w < W; ++w) {
            if (win_has_speech[w]) active_windows.push_back(w);
        }
        if (active_windows.empty()) {
            return 1; // Silence-only audio
        }

        struct EmbTask {
            size_t win_idx;
            int local_spk;
            bool is_clean; // true if extracted from clean non-overlapping mask
        };

        std::vector<EmbTask> all_tasks;
        std::vector<float> all_embeddings; // [all_tasks.size(), 256]

        std::vector<float> fbank_buf(static_cast<size_t>(kMaxBatch) * kFBankBins * kFBankFrames);
        float single_emb[kEmbDim];

        // Pre-allocate reusable CoreML inputs outside the window loop.
        // Embedding.mlmodelc has an un-enumerated RangeDim with default B=1: passing
        // B=1 keeps 100% of WeSpeaker ResNet34 ops on the Apple Neural Engine (vs
        // silent 16-core CPU BNNS fallback at B>1).
        MLMultiArray* fbankAudioArr = [[MLMultiArray alloc] initWithShape:@[@(kMaxBatch), @(1), @(kChunkSamples)]
                                                                 dataType:MLMultiArrayDataTypeFloat32
                                                                    error:&err];
        if (!fbankAudioArr) {
            write_err(err_buf, err_buf_len, "alloc FBank audio failed: " + ns_error_str(err));
            return 0;
        }
        MLDictionaryFeatureProvider* fbankIn =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"audio": fbankAudioArr} error:&err];
        if (!fbankIn) {
            write_err(err_buf, err_buf_len, "FBank provider failed: " + ns_error_str(err));
            return 0;
        }

        MLMultiArray* fbIn = [[MLMultiArray alloc]
            initWithShape:@[@(1), @(1), @(kFBankBins), @(kFBankFrames)]
                 dataType:MLMultiArrayDataTypeFloat32
                    error:&err];
        MLMultiArray* wtIn = [[MLMultiArray alloc]
            initWithShape:@[@(1), @(kSegFrames)]
                 dataType:MLMultiArrayDataTypeFloat32
                    error:&err];
        if (!fbIn || !wtIn) {
            write_err(err_buf, err_buf_len, "alloc Embedding inputs failed: " + ns_error_str(err));
            return 0;
        }
        MLDictionaryFeatureProvider* embIn = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"fbank_features": fbIn, @"weights": wtIn}
                         error:&err];
        if (!embIn) {
            write_err(err_buf, err_buf_len, "Embedding provider failed: " + ns_error_str(err));
            return 0;
        }

        float* fb_dst = static_cast<float*>(fbIn.dataPointer);
        const NSInteger fb_s2 = fbIn.strides[2].integerValue;
        const NSInteger fb_s3 = fbIn.strides[3].integerValue;
        const bool fb_packed = (fb_s3 == 1 && fb_s2 == kFBankFrames);

        float* wt_dst = static_cast<float*>(wtIn.dataPointer);
        const NSInteger wt_s1 = wtIn.strides[1].integerValue;

        for (size_t aw_base = 0; aw_base < active_windows.size(); aw_base += kMaxBatch) {
            @autoreleasepool {
                int Bw = static_cast<int>(std::min<size_t>(kMaxBatch, active_windows.size() - aw_base));

                // Prepare window starts for this active-window batch
                std::vector<size_t> batch_win_starts(static_cast<size_t>(Bw));
                for (int b = 0; b < Bw; ++b) {
                    batch_win_starts[static_cast<size_t>(b)] = win_starts[active_windows[aw_base + b]];
                }

                fill_audio_multiarray(fbankAudioArr, Bw, kMaxBatch, audio_16k, n_samples, batch_win_starts, 0);

                id<MLFeatureProvider> fbankPred = [handle->fbank_model predictionFromFeatures:fbankIn error:&err];
                if (!fbankPred) {
                    write_err(err_buf, err_buf_len, "FBank prediction failed: " + ns_error_str(err));
                    return 0;
                }
                MLMultiArray* fbankArr = [fbankPred featureValueForName:@"fbank_features"].multiArrayValue;
                if (!fbankArr) {
                    write_err(err_buf, err_buf_len, "missing fbank_features output");
                    return 0;
                }
                copy_multiarray_4d(fbankArr, Bw, 1, kFBankBins, kFBankFrames, fbank_buf.data());

                // Collect (local_b_in_Bw, win_idx, local_spk, is_clean) embedding items for this group
                struct PendingEmb {
                    int b_in_group;
                    size_t win_idx;
                    int local_spk;
                    bool is_clean;
                };
                std::vector<PendingEmb> pending;
                pending.reserve(static_cast<size_t>(Bw) * 2);
                for (int b = 0; b < Bw; ++b) {
                    size_t w = active_windows[aw_base + b];
                    for (int s = 0; s < kLocalSpeakers; ++s) {
                        if (win_clean_cnt[w * kLocalSpeakers + s] >= kMinCleanFrames) {
                            pending.push_back({b, w, s, true});
                        } else if (win_active_cnt[w * kLocalSpeakers + s] >= kMinActiveFrames) {
                            pending.push_back({b, w, s, false});
                        }
                    }
                }

                // Run Embedding.mlmodelc at static default B=1 for 100% ANE execution.
                int last_copied_b = -1;
                for (size_t idx = 0; idx < pending.size(); ++idx) {
                    @autoreleasepool {
                        const auto& item = pending[idx];
                        if (item.b_in_group != last_copied_b) {
                            const float* fb_src = fbank_buf.data() +
                                static_cast<size_t>(item.b_in_group) * kFBankBins * kFBankFrames;
                            if (fb_packed) {
                                std::memcpy(fb_dst, fb_src,
                                            static_cast<size_t>(kFBankBins) * kFBankFrames * sizeof(float));
                            } else {
                                for (int m = 0; m < kFBankBins; ++m) {
                                    for (int t = 0; t < kFBankFrames; ++t) {
                                        fb_dst[m * fb_s2 + t * fb_s3] = fb_src[m * kFBankFrames + t];
                                    }
                                }
                            }
                            last_copied_b = item.b_in_group;
                        }

                        const uint8_t* cmask = win_clean_mask.data() +
                            (item.win_idx * kLocalSpeakers + item.local_spk) * kSegFrames;
                        if (wt_s1 == 1) {
                            if (item.is_clean) {
                                for (int f = 0; f < kSegFrames; ++f) {
                                    wt_dst[f] = static_cast<float>(cmask[f]);
                                }
                            } else {
                                for (int f = 0; f < kSegFrames; ++f) {
                                    float prob = win_probs[(item.win_idx * kSegFrames + f) * kLocalSpeakers + item.local_spk];
                                    wt_dst[f] = (prob >= 0.5f) ? 1.0f : 0.0f;
                                }
                            }
                        } else {
                            for (int f = 0; f < kSegFrames; ++f) {
                                float wval = 0.0f;
                                if (item.is_clean) {
                                    wval = static_cast<float>(cmask[f]);
                                } else {
                                    float prob = win_probs[(item.win_idx * kSegFrames + f) * kLocalSpeakers + item.local_spk];
                                    wval = (prob >= 0.5f) ? 1.0f : 0.0f;
                                }
                                wt_dst[f * wt_s1] = wval;
                            }
                        }

                        id<MLFeatureProvider> embPred = [handle->emb_model predictionFromFeatures:embIn error:&err];
                        if (!embPred) {
                            write_err(err_buf, err_buf_len, "Embedding prediction failed: " + ns_error_str(err));
                            return 0;
                        }
                        MLMultiArray* embArr = [embPred featureValueForName:@"embedding"].multiArrayValue;
                        if (!embArr) {
                            write_err(err_buf, err_buf_len, "missing embedding output");
                            return 0;
                        }
                        copy_multiarray_2d(embArr, 1, kEmbDim, single_emb);

                        bool valid = true;
                        float nsq = 0.0f;
                        for (int d = 0; d < kEmbDim; ++d) {
                            if (!std::isfinite(single_emb[d])) { valid = false; break; }
                            nsq += single_emb[d] * single_emb[d];
                        }
                        if (!valid || nsq < 1e-8f) continue;

                        all_tasks.push_back({item.win_idx, item.local_spk, item.is_clean});
                        all_embeddings.insert(all_embeddings.end(), single_emb, single_emb + kEmbDim);
                    }
                }
            }
        }

        if (all_tasks.empty()) {
            return 1;
        }

        // 4. Separate clean single-speaker embeddings for AHC + PLDA + VBx clustering.
        std::vector<float> clean_embeddings;
        std::vector<size_t> clean_task_indices;
        clean_task_indices.reserve(all_tasks.size());
        for (size_t i = 0; i < all_tasks.size(); ++i) {
            if (all_tasks[i].is_clean) {
                clean_task_indices.push_back(i);
                clean_embeddings.insert(clean_embeddings.end(),
                                        all_embeddings.begin() + i * kEmbDim,
                                        all_embeddings.begin() + (i + 1) * kEmbDim);
            }
        }
        // Fallback: if audio was 100% overlapping speech, cluster all valid embeddings.
        if (clean_task_indices.empty()) {
            for (size_t i = 0; i < all_tasks.size(); ++i) {
                clean_task_indices.push_back(i);
            }
            clean_embeddings = all_embeddings;
        }

        const int N_clean = static_cast<int>(clean_task_indices.size());
        std::vector<int32_t> clean_labels(static_cast<size_t>(N_clean), 0);
        std::vector<float> centroids(static_cast<size_t>(N_clean) * kEmbDim, 0.0f);
        int32_t M = 0;

        if (!wx_vbx_cluster(
                clean_embeddings.data(), N_clean,
                handle->mean1.data(), handle->lda.data(), handle->mean2.data(),
                handle->mu.data(), handle->tr.data(), handle->psi.data(),
                ahc_threshold, fa, fb,
                min_speakers, max_speakers,
                distinct_cos_floor, min_cameo_windows,
                clean_labels.data(), centroids.data(), &M) || M <= 0) {
            write_err(err_buf, err_buf_len, "wx_vbx_cluster failed");
            return 0;
        }

        // 5. Optimal per-window local-to-global speaker matching (1-to-1 when M >= active_local).
        // First map (w, s) -> index in all_tasks (or -1).
        std::vector<int> ws_to_task(W * kLocalSpeakers, -1);
        for (size_t i = 0; i < all_tasks.size(); ++i) {
            ws_to_task[all_tasks[i].win_idx * kLocalSpeakers + all_tasks[i].local_spk] = static_cast<int>(i);
        }

        // Precompute L2-normalized all_embeddings for cosine similarity against centroids[0..M-1].
        std::vector<float> norm_all = all_embeddings;
        for (size_t i = 0; i < all_tasks.size(); ++i) {
            float* row = norm_all.data() + i * kEmbDim;
            float nsq = 0.0f;
            vDSP_svesq(row, 1, &nsq, static_cast<vDSP_Length>(kEmbDim));
            float inv = 1.0f / std::sqrt(std::max(nsq, 1e-12f));
            vDSP_vsmul(row, 1, &inv, row, 1, static_cast<vDSP_Length>(kEmbDim));
        }

        // Compute similarities [all_tasks.size(), M] via single BLAS GEMM.
        std::vector<float> sims(all_tasks.size() * static_cast<size_t>(M), 0.0f);
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            static_cast<int>(all_tasks.size()), M, kEmbDim,
            1.0f, norm_all.data(), kEmbDim,
            centroids.data(), kEmbDim,
            0.0f, sims.data(), M
        );

        std::vector<int32_t> ws_global_spk(W * kLocalSpeakers, -1);
        for (size_t w = 0; w < W; ++w) {
            int local_list[kLocalSpeakers];
            int task_list[kLocalSpeakers];
            int n_loc = 0;
            for (int s = 0; s < kLocalSpeakers; ++s) {
                int tid = ws_to_task[w * kLocalSpeakers + s];
                if (tid >= 0) {
                    local_list[n_loc] = s;
                    task_list[n_loc] = tid;
                    n_loc += 1;
                }
            }
            if (n_loc == 0) continue;

            if (n_loc == 1 || M == 1) {
                for (int i = 0; i < n_loc; ++i) {
                    const float* row = sims.data() + static_cast<size_t>(task_list[i]) * M;
                    int best_m = static_cast<int>(std::max_element(row, row + M) - row);
                    ws_global_spk[w * kLocalSpeakers + local_list[i]] = best_m;
                }
            } else if (n_loc == 2) {
                const float* r0 = sims.data() + static_cast<size_t>(task_list[0]) * M;
                const float* r1 = sims.data() + static_cast<size_t>(task_list[1]) * M;
                int bm0 = 0, bm1 = 1;
                float best_sum = -std::numeric_limits<float>::infinity();
                for (int m0 = 0; m0 < M; ++m0) {
                    for (int m1 = 0; m1 < M; ++m1) {
                        if (m0 == m1) continue;
                        float sc = r0[m0] + r1[m1];
                        if (sc > best_sum) { best_sum = sc; bm0 = m0; bm1 = m1; }
                    }
                }
                ws_global_spk[w * kLocalSpeakers + local_list[0]] = bm0;
                ws_global_spk[w * kLocalSpeakers + local_list[1]] = bm1;
            } else { // n_loc == 3
                const float* r0 = sims.data() + static_cast<size_t>(task_list[0]) * M;
                const float* r1 = sims.data() + static_cast<size_t>(task_list[1]) * M;
                const float* r2 = sims.data() + static_cast<size_t>(task_list[2]) * M;
                if (M >= 3) {
                    // Exact optimal over top-4 candidates per local speaker (guaranteed optimal for 3 items).
                    auto top4 = [&](const float* r) {
                        std::vector<int> idx(static_cast<size_t>(M));
                        for (int m = 0; m < M; ++m) idx[static_cast<size_t>(m)] = m;
                        int k = std::min(4, M);
                        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                          [&](int a, int b) { return r[a] > r[b]; });
                        idx.resize(static_cast<size_t>(k));
                        return idx;
                    };
                    auto c0 = top4(r0), c1 = top4(r1), c2 = top4(r2);
                    int bm0 = c0[0], bm1 = c1[0], bm2 = c2[0];
                    float best_sum = -std::numeric_limits<float>::infinity();
                    for (int m0 : c0) {
                        for (int m1 : c1) {
                            if (m1 == m0) continue;
                            for (int m2 : c2) {
                                if (m2 == m0 || m2 == m1) continue;
                                float sc = r0[m0] + r1[m1] + r2[m2];
                                if (sc > best_sum) { best_sum = sc; bm0 = m0; bm1 = m1; bm2 = m2; }
                            }
                        }
                    }
                    ws_global_spk[w * kLocalSpeakers + local_list[0]] = bm0;
                    ws_global_spk[w * kLocalSpeakers + local_list[1]] = bm1;
                    ws_global_spk[w * kLocalSpeakers + local_list[2]] = bm2;
                } else {
                    for (int i = 0; i < n_loc; ++i) {
                        const float* row = sims.data() + static_cast<size_t>(task_list[i]) * M;
                        ws_global_spk[w * kLocalSpeakers + local_list[i]] =
                            static_cast<int>(std::max_element(row, row + M) - row);
                    }
                }
            }
        }

        // 6. Overlap-add per-window local probabilities onto global frame timeline.
        const size_t total_frames = static_cast<size_t>(std::ceil(total_duration / kFrameStepSec)) + 2;
        std::vector<float> global_act(total_frames * static_cast<size_t>(M), 0.0f);
        std::vector<float> global_cnt(total_frames, 0.0f);

        for (size_t w = 0; w < W; ++w) {
            const double w_start_sec = static_cast<double>(win_starts[w]) / static_cast<double>(kSampleRate);
            int gmap[kLocalSpeakers] = {
                ws_global_spk[w * kLocalSpeakers + 0],
                ws_global_spk[w * kLocalSpeakers + 1],
                ws_global_spk[w * kLocalSpeakers + 2]
            };
            for (int f = 0; f < kSegFrames; ++f) {
                const double t = w_start_sec + kReceptiveStartSec + static_cast<double>(f) * kFrameStepSec;
                if (t > total_duration) break;
                const size_t gf = static_cast<size_t>(std::llround(t / kFrameStepSec));
                if (gf >= total_frames) continue;

                global_cnt[gf] += 1.0f;
                const float* p = win_probs.data() + (w * kSegFrames + f) * kLocalSpeakers;
                float* dst = global_act.data() + gf * static_cast<size_t>(M);
                for (int s = 0; s < kLocalSpeakers; ++s) {
                    if (gmap[s] >= 0 && p[s] > 0.0f) {
                        dst[gmap[s]] += p[s];
                    }
                }
            }
        }

        // 7. Threshold global probabilities & reconstruct turns per speaker.
        std::vector<Turn> turns;
        const float kMinGapMerge = 0.15f;
        const float kMinTurnDur = 0.08f;

        for (int m = 0; m < M; ++m) {
            std::vector<Turn> spk_turns;
            bool in_seg = false;
            size_t seg_start_f = 0;

            for (size_t gf = 0; gf < total_frames; ++gf) {
                float prob = (global_cnt[gf] > 0.0f)
                    ? (global_act[gf * static_cast<size_t>(M) + m] / global_cnt[gf])
                    : 0.0f;
                bool active = (prob >= 0.5f);
                if (active && !in_seg) {
                    in_seg = true;
                    seg_start_f = gf;
                } else if (!active && in_seg) {
                    in_seg = false;
                    float st = static_cast<float>(seg_start_f * kFrameStepSec);
                    float en = static_cast<float>(std::min(total_duration, gf * kFrameStepSec));
                    if (!spk_turns.empty() && (st - spk_turns.back().end) <= kMinGapMerge) {
                        spk_turns.back().end = en;
                    } else {
                        spk_turns.push_back({st, en, m});
                    }
                }
            }
            if (in_seg) {
                float st = static_cast<float>(seg_start_f * kFrameStepSec);
                float en = static_cast<float>(total_duration);
                if (!spk_turns.empty() && (st - spk_turns.back().end) <= kMinGapMerge) {
                    spk_turns.back().end = en;
                } else {
                    spk_turns.push_back({st, en, m});
                }
            }

            for (const auto& t : spk_turns) {
                if ((t.end - t.start) >= kMinTurnDur) {
                    turns.push_back(t);
                }
            }
        }

        std::sort(turns.begin(), turns.end(), [](const Turn& a, const Turn& b) {
            if (a.start != b.start) return a.start < b.start;
            return a.end < b.end;
        });

        const size_t n_turns = turns.size();
        if (n_turns == 0) {
            return 1;
        }

        float* s_buf = static_cast<float*>(std::malloc(n_turns * sizeof(float)));
        float* e_buf = static_cast<float*>(std::malloc(n_turns * sizeof(float)));
        int32_t* k_buf = static_cast<int32_t*>(std::malloc(n_turns * sizeof(int32_t)));
        if (!s_buf || !e_buf || !k_buf) {
            std::free(s_buf);
            std::free(e_buf);
            std::free(k_buf);
            write_err(err_buf, err_buf_len, "out of memory allocating diarization turns");
            return 0;
        }
        for (size_t i = 0; i < n_turns; ++i) {
            s_buf[i] = turns[i].start;
            e_buf[i] = turns[i].end;
            k_buf[i] = turns[i].speaker;
        }

        *out_starts = s_buf;
        *out_ends = e_buf;
        *out_speakers = k_buf;
        *out_count = n_turns;
        return 1;
    }
}
