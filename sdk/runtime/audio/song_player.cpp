#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "audio/song_player.h"

#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <shlwapi.h>
#include <wrl/client.h>
#include <xaudio2.h>

#include <chrono>
#include <deque>

#include "audio/device_watch.h"

using Microsoft::WRL::ComPtr;

namespace audio {

namespace {

constexpr DWORD kAudio = DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
constexpr size_t kQueued = 3;
constexpr auto kRetry = std::chrono::seconds(1);  // between tries to open a device

}  // namespace

struct SongPlayer::Impl {
    DeviceWatch watch;
    std::chrono::steady_clock::time_point retry;
    ComPtr<IXAudio2> x2;
    IXAudio2MasteringVoice* master = nullptr;
    IXAudio2SourceVoice* voice = nullptr;
    uint32_t channels = 0;
    uint32_t rate = 0;
    ComPtr<IMFSourceReader> reader;
    std::deque<std::vector<int16_t>> blocks;
    bool decoding = false;
    bool song = false;

    uint32_t Queued() {
        XAUDIO2_VOICE_STATE st{};
        voice->GetState(&st, XAUDIO2_VOICE_NOSAMPLESPLAYED);
        while (blocks.size() > st.BuffersQueued) blocks.pop_front();
        return st.BuffersQueued;
    }

    void Close() {
        if (voice) voice->DestroyVoice();
        if (master) master->DestroyVoice();
        voice = nullptr;
        master = nullptr;
        x2.Reset();
        watch.lost = false;
    }

    // remade when the format differs or the device is lost
    bool Fit(uint32_t song_channels, uint32_t song_rate) {
        if (watch.lost) Close();
        if (!x2 && (FAILED(XAudio2Create(&x2, 0, XAUDIO2_DEFAULT_PROCESSOR)) ||
                    FAILED(x2->RegisterForCallbacks(&watch)) || FAILED(x2->CreateMasteringVoice(&master)))) {
            x2.Reset();
            return false;
        }
        if (voice && channels == song_channels && rate == song_rate) return true;
        if (voice) voice->DestroyVoice();
        voice = nullptr;
        blocks.clear();
        WAVEFORMATEX f{};
        f.wFormatTag = WAVE_FORMAT_PCM;
        f.nChannels = WORD(song_channels);
        f.nSamplesPerSec = song_rate;
        f.wBitsPerSample = 16;
        f.nBlockAlign = WORD(song_channels * 2);
        f.nAvgBytesPerSec = song_rate * f.nBlockAlign;
        if (FAILED(x2->CreateSourceVoice(&voice, &f))) return false;
        channels = song_channels;
        rate = song_rate;
        return SUCCEEDED(voice->Start());
    }

    // the song waits for a device, then plays on past what was queued
    void Reopen() {
        auto now = std::chrono::steady_clock::now();
        if (now < retry) return;
        retry = now + kRetry;
        Fit(channels, rate);
    }

    // false at the end
    bool Decode(std::vector<int16_t>& out) {
        out.clear();
        while (out.empty()) {
            DWORD flags = 0;
            ComPtr<IMFSample> sample;
            if (FAILED(reader->ReadSample(kAudio, 0, nullptr, &flags, nullptr, &sample))) return false;
            if (flags & MF_SOURCE_READERF_ENDOFSTREAM) return false;
            ComPtr<IMFMediaBuffer> buffer;
            if (!sample || FAILED(sample->ConvertToContiguousBuffer(&buffer))) continue;
            BYTE* data = nullptr;
            DWORD size = 0;
            if (FAILED(buffer->Lock(&data, nullptr, &size))) return false;
            auto* first = reinterpret_cast<const int16_t*>(data);
            out.assign(first, first + size / 2);
            buffer->Unlock();
        }
        return true;
    }

    void Submit(std::vector<int16_t> block) {
        blocks.push_back(std::move(block));
        XAUDIO2_BUFFER b{};
        b.AudioBytes = UINT32(blocks.back().size() * 2);
        b.pAudioData = reinterpret_cast<const BYTE*>(blocks.back().data());
        voice->SubmitSourceBuffer(&b);
    }
};

SongPlayer::SongPlayer() : impl_(std::make_unique<Impl>()) {}

SongPlayer::~SongPlayer() {
    Stop();
    impl_->Close();
}

bool SongPlayer::Load(const std::vector<uint8_t>& file, const std::wstring& name) {
    Stop();
    ComPtr<IStream> stream;
    stream.Attach(SHCreateMemStream(file.data(), UINT(file.size())));
    ComPtr<IMFByteStream> bytes;
    if (!stream || FAILED(MFCreateMFByteStreamOnStream(stream.Get(), &bytes))) return false;
    ComPtr<IMFSourceResolver> resolver;
    if (FAILED(MFCreateSourceResolver(&resolver))) return false;
    constexpr DWORD kResolve =
        MF_RESOLUTION_MEDIASOURCE | MF_RESOLUTION_CONTENT_DOES_NOT_HAVE_TO_MATCH_EXTENSION_OR_MIME_TYPE;
    MF_OBJECT_TYPE type = MF_OBJECT_INVALID;
    ComPtr<IUnknown> object;
    if (FAILED(resolver->CreateObjectFromByteStream(bytes.Get(), name.c_str(), kResolve, nullptr, &type, &object))) {
        return false;
    }
    ComPtr<IMFMediaSource> source;
    ComPtr<IMFSourceReader> reader;
    if (FAILED(object.As(&source)) || FAILED(MFCreateSourceReaderFromMediaSource(source.Get(), nullptr, &reader))) {
        return false;
    }
    ComPtr<IMFMediaType> want;
    if (FAILED(MFCreateMediaType(&want))) return false;
    want->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    want->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
    want->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
    reader->SetStreamSelection(DWORD(MF_SOURCE_READER_ALL_STREAMS), FALSE);
    reader->SetStreamSelection(kAudio, TRUE);
    ComPtr<IMFMediaType> got;
    if (FAILED(reader->SetCurrentMediaType(kAudio, nullptr, want.Get())) ||
        FAILED(reader->GetCurrentMediaType(kAudio, &got))) {
        return false;
    }
    UINT32 channels = 0;
    UINT32 rate = 0;
    got->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &channels);
    got->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &rate);
    if (!channels || !rate || !impl_->Fit(channels, rate)) return false;
    impl_->reader = reader;
    impl_->decoding = true;
    impl_->song = true;
    return true;
}

void SongPlayer::Stop() {
    impl_->reader.Reset();
    impl_->decoding = false;
    impl_->song = false;
    if (impl_->voice) impl_->voice->FlushSourceBuffers();
}

bool SongPlayer::Pump() {
    if (!impl_->song) return false;
    if (!impl_->voice || impl_->watch.lost) {
        impl_->Reopen();
        return false;
    }
    while (impl_->decoding && impl_->Queued() < kQueued) {
        std::vector<int16_t> block;
        if (impl_->Decode(block)) {
            impl_->Submit(std::move(block));
        } else {
            impl_->decoding = false;
            impl_->reader.Reset();
        }
    }
    if (impl_->decoding || impl_->Queued()) return false;
    impl_->song = false;
    return true;
}

void SongPlayer::SetPaused(bool paused) {
    if (!impl_->voice) return;
    if (paused) impl_->voice->Stop();
    else impl_->voice->Start();
}

void SongPlayer::SetVolume(float volume) {
    if (impl_->voice) impl_->voice->SetVolume(volume);
}

}  // namespace audio
