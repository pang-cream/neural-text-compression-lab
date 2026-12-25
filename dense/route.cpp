// Greedy traversal followed by local reversal moves for decaying neighbourhood affinity.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <stdexcept>
using namespace std;
using Order=vector<unsigned>;
class Reorder {
    int n;
    const float* s;
    const uint32_t* lengths;
    vector<unsigned> path,index;
    vector<vector<unsigned>> near;
    vector<float> decay;
    int span;
    float pair(int x,int y) const {return s[size_t(x)*n+y];}
    // A reversal preserves every internal distance. Compare exactly those
    // terms that cross its two endpoints within the chosen horizon.
    double boundary(int start,int outer,int last,int step) const {
        double sum=0;
        for(int x=outer, d=1; d<=span && x>=0 && x<n; x-=step, ++d) {
            const float* row=s+size_t(path[x])*n;
            int a=start,b=last;
            double factor=decay[d-1];
            for(int dist=d;dist<=span;++dist) {
                sum+=factor*(row[path[b]]-row[path[a]]);
                if(a==last) break;
                a+=step; b-=step; factor*=decay[1];
            }
        }
        return sum;
    }
    double gain(int a,int b) const {
        if(a>=b) return 0;
        return boundary(a,a-1,b,1)+boundary(b,b+1,a,-1);
    }
    void reverse_part(int a,int b) {
        reverse(path.begin()+a,path.begin()+b+1);
        for(int i=a;i<=b;++i) index[path[i]]=i;
    }
    void greedy() {
        vector<float> recent(n);
        vector<bool> available(n,true);
        int cur=max_element(lengths,lengths+n)-lengths;
        for(int i=0;i<n;++i) {
            path[i]=cur;
            available[cur]=false;
            const float* row=s+size_t(cur)*n;
            int next=-1;
            float best=-1;
            for(int j=0;j<n;++j) if(available[j]) {
                float v=recent[j]=recent[j]*decay[1]+row[j];
                if(v>best) {best=v;next=j;}
            }
            cur=next;
        }
    }
    void rank(int k) {
        Order candidates(n);
        for(int i=0;i<n;++i) {
            for(int j=0;j<n;++j) candidates[j]=j;
            const float* row=s+size_t(i)*n;
            auto less=[row](unsigned x,unsigned y) {
                return row[x]==row[y]?x<y:row[x]>row[y];
            };
            partial_sort(candidates.begin(),candidates.begin()+k,candidates.end(),less);
            near[i].assign(candidates.begin(),candidates.begin()+k);
        }
    }
public:
    Reorder(int count,const float* scores,const uint32_t* dims,float rho,int maxspan):
        n(count),s(scores),lengths(dims),path(n),index(n),near(n),decay(maxspan+1),span(maxspan) {
        decay[0]=1;
        for(int i=1;i<=span;++i) decay[i]=decay[i-1]*rho;
    }
    int fit(uint16_t* dest,int rounds,int k) {
        greedy();
        int changes=0;
        if(rounds>0) {
            rank(min(n,k));
            for(int i=0;i<n;++i) index[path[i]]=i;
            for(int step=0;step<rounds;++step) {
                int tot=0;
                for(int i=0;i<n;++i) {
                    double best=1.e-8;
                    int l=0,r=0;
                    for(unsigned x:near[i]) {
                        int a=index[i],b=index[x];
                        if(abs(a-b)<2) continue;
                        if(a>b) swap(a,b);
                        double u=gain(a+1,b), v=gain(a,b-1);
                        if(u>best) {l=a+1;r=b;best=u;}
                        if(v>best) {l=a;r=b-1;best=v;}
                    }
                    if(r>l) {reverse_part(l,r);++tot;}
                }
                changes+=tot;
                if(tot==0) break;
            }
        }
        if(lengths[path.front()]<lengths[path.back()]) reverse(path.begin(),path.end());
        copy(path.begin(),path.end(),dest);
        return changes;
    }
};
extern "C" int reorder(int n,const float* s,const uint32_t* lengths,uint16_t* dest) {
    if(n<1 || n>65535 || !s || !lengths || !dest) return -1;
    try {
        Reorder opt(n,s,lengths,.96f,28);
        return opt.fit(dest,8,24);
    } catch(...) {
        return -1;
    }
}
