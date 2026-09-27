graph TD
    %% Стиль для блоков
    classDef encoderStyle fill:#f2f7f2,stroke:#3b7a57,stroke-width:2px;
    classDef decoderStyle fill:#fcf8f2,stroke:#d9822b,stroke-width:2px;
    classDef mechanismStyle fill:#f4f4fc,stroke:#5c5caa,stroke-width:2px;

    %% Энкодер
    subgraph ENCODER [BiLSTM Encoder]
        src[Входные токены: x] --> EncEmb["Embedding Layer (55 -> 256)"]
        EncEmb --> BiLSTM["1-й слой: BiLSTM (256 -> 512)"]
        BiLSTM --> UniLSTM["2-й слой: UniLSTM (512 -> 512)"]
        UniLSTM --> EncOut["H_enc: Выходы энкодера (Batch x Seq_Len x 512)"]
    end
    class ENCODER,EncEmb,BiLSTM,UniLSTM,EncOut encoderStyle;

    %% Декодер
    subgraph DECODER [Pointer-Generator Decoder]
        trg[Токен на шаге t] --> DecEmb["Embedding Layer (55 -> 256)"]
        
        %% Внимание
        EncOut --> Attn["Bahdanau Attention (W, U, v)"]
        LastH["H_dec с предыдущего шага (512)"] --> Attn
        Attn --> Context["Контекстный вектор: c_t (512)"]
        
        %% Поток LSTM слоев
        Context & DecEmb --> ConcatInput["Concat Input (512 + 256 = 768)"]
        ConcatInput --> LSTM0["LSTM Слои: Layer 0 (768 -> 512)"]
        LSTM0 --> LSTM1["LSTM Слои: Layer 1 (512 -> 512)"]
        
        %% Residual Connection
        LSTM0 --> Residual[+]
        LSTM1 --> Residual
        Residual --> DecOut["Выход декодера: s_t (512)"]
    end
    class DECODER,DecEmb,Attn,Context,ConcatInput,LSTM0,LSTM1,Residual,DecOut decoderStyle;

    %% Механизм генерации и копирования
    subgraph MECHANISM [Pointer-Generator Output]
        Context & LastH & DecEmb --> PGenLinear["Linear Layer (1280 -> 1)"]
        PGenLinear --> Sigmoid[Sigmoid]
        Sigmoid --> p_gen((p_gen))
        
        DecOut & Context --> ConcatOut["Concat Output (512 + 512 = 1024)"]
        ConcatOut --> FCOut["FC Layer (1024 -> 55)"]
        FCOut --> Softmax1[Softmax]
        Softmax1 --> VocabDist[P_vocab]
        
        Attn --> AttnDist["Распределение внимания (P_copy)"]
        
        p_gen & VocabDist --> Mult1["x p_gen"]
        p_gen & AttnDist --> Mult2["x (1 - p_gen)"]
        
        Mult1 & Mult2 --> Scatter[scatter_add_]
        Scatter --> FinalProb["Итоговый лог вероятностей (Batch x 55)"]
    end
    class MECHANISM,PGenLinear,Sigmoid,p_gen,ConcatOut,FCOut,Softmax1,VocabDist,AttnDist,Mult1,Mult2,Scatter,FinalProb mechanismStyle;