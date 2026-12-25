// A small network trained prequentially, one update after coding each bit.
// Output starts at zero so it learns residual errors of the linear experts.
// Weight initialization is independent of any corpus or training checkpoint.
struct Calibrator {
    static constexpr int HIDDEN=16;
    alignas(64) float hidden[HIDDEN][INPUTS]{};
    float bias[HIDDEN]{}, output[HIDDEN]{}, h[HIDDEN]{};
    float gain=0;

    Calibrator() {
        uint32_t seed=71123;
        for (auto& row:hidden) {
            for (auto& w:row) {
                seed=seed*1664525u+1013904223u;
                w=(float(seed>>16)-32768.f)*(1.f/327680.f);
            }
        }
    }
    float forward(const float* x) {
        float out=0;
        for (int j=0;j<HIDDEN;++j) {
            float lane[8]{};
            for (int k=0;k<INPUTS;k+=8)
                for (int m=0;m<8;++m) lane[m]+=hidden[j][k+m]*x[k+m];
            float z=bias[j];
            for (auto a:lane) z+=a;
            h[j]=std::clamp(z,0.f,2.f);
            out+=h[j]*output[j];
        }
        return out;
    }
    void update(const float* x,float error) {
        for (int j=0;j<HIDDEN;++j) {
            if (h[j]>0 && h[j]<2) {
                float d=error*output[j]*.002f;
                bias[j]+=d;
                for (int k=0;k<INPUTS;++k) hidden[j][k]+=d*x[k];
            }
            output[j]+=h[j]*error*.001f;
        }
    }
};

// Independent binned logistic calibration by confidence, context strength,
// copy state and neural agreement. The initial mapping is the identity.
struct CalibrationTable {
    float delta[5][4096]{};
    unsigned where[5]{};
    float correct(float z,int depth,int longest,int context,int match,int agree) {
        int bin=std::clamp(int(32+z*4),0,63);
        where[0]=bin;
        where[1]=depth*64+bin;
        where[2]=(longest*2+match)*64+bin;
        where[3]=(context*2+match)*64+bin;
        where[4]=(context*4+match*2+agree)*64+bin;
        for (int i=0;i<5;++i) z+=delta[i][where[i]];
        return z;
    }
    void update(float error) {
        for (int i=0;i<5;++i) delta[i][where[i]]+=.004f*error;
    }
};
