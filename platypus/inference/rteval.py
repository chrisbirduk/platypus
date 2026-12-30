"""12 Dec kra121 REAL-TEXT EVALUATION OF THE SYSTEM (inf_rt_eval; READOUT - nothing reaches training or answers; gold labels used only to score).

The audit of 12 Dec found the headline results rest on the synthetic rule world and planted probes; on real text only a rank-among-10
readout existed (from the weights: 0.14, chance 0.10, relation prior 0.16). Here the Re-DocRED Wikipedia documents every run reads are
asked in plain wording (the subject-first templates, 'Stockholm is located in ') THROUGH THE WHOLE SYSTEM:

  QUESTIONS (gold relations of the embedded benchmark; capped per group):
    STATED          subject and answer in ONE sentence of a document the model has read
    DOCUMENT-LEVEL  both in a read document, never in one sentence (needs inference within the document)
    TWO-STEP        'A r1 B' and 'B r2 C' each stated in a sentence read, 'A r3 C' gold but stated in NO sentence read (real-text composition)
    UNREAD          from documents of domains not yet visited (the system should hold nothing)
    FRESH           an invented subject with a template of a stated question (any answer is a false memory)
  CANDIDATES (label-free): the trunk's own top first bytes continued greedily ('It is on record that A r '); the answers the trunk reads
    in context from the k stored sentences nearest the question in the memory code, searched over the WHOLE STORE (the code trained at
    this sleep, applied to every stored real sentence); the objects the reader's evidence record holds for the subject (any relation);
    the system's own WRITTEN real-text inferences about the subject (premises store, inf_rti_write)
  VERIFY: each candidate statement 'A r C.' gets its support (best cosine to a stored sentence, whole store); the system's answer is the
    best-supported candidate, given only when its support clears a cut set on the FRESH questions' best supports (label-free: they are
    invented); else NO ANSWER.
  REPORTED per group: the trunk alone (greedy, always answers) right; answer among the candidates; the system at the FRESH 95% cut:
    answered, right, WRONG (false memories), no answer; and the cut curve (FRESH 90 / 95 / 99%). Right = the candidate equals a gold
    answer for (subject, relation) after lower-casing and dropping punctuation (strict: a part of a multi-word name is wrong).
  TWO-STEP, STEP BY STEP WITH THE GOLD RULE (diagnostic, labelled: the rule r1, r2 is given): hop 1 'A r1 ' through the same system path,
    hop 2 '<its answer> r2 '; belief = the weaker hop's support; is each premise retrievable and does the chain reach C?
  WRITTEN REAL-TEXT INFERENCES: the premises store's written inferences scored by their own labels and, where both names are benchmark
    entities, against the directed gold (any relation from A to C)."""
import re, time, zlib, collections
import numpy as np
import torch

# DIRECTED gold relations of the embedded benchmark (12 Dec kra121): the embed's 'rel' list stores each pair UNORDERED with the relation
# types of BOTH directions merged ('Colorado | Yuma County': P131 and P150), so a question built from it can be backwards ('Norway is located
# in' -> Audnedal). Rebuilt from the Re-DocRED source files (train / dev / test revised, all 262 documents matched by text): (head id, tail id,
# relation), ids of the embed's entities (a label kept when both of its entities' mention names name an embed entity). zlib + base85.
_BENCH_DIR = 'c-nlON0J384nXhH>%T~>;1;u=nEPL2kc5$|-elB&CE=393i03n=KM?fOXc^^f6DjI|9%SeM5O&v$?JFi+WFnSZ!D5ZvIGoxN~QK$l+q<&fKY;3bWE3k0Y|C->ipnk2v%A~?<CPTDQOHOE0u!GM@srpo_D<WCq=scq!>AZI)91t-p=m~Q~j=!{y*#fJ(HH7`BT5s*Q*XN=cGV^nROI(fC-~iLt6Q?Qv2q>h`RU<^7ksG`y0luezW8If%F~HTAz=kum096`R70NE9ZBT1t|dV?_m_i4`md{Lxzy@D$f@H{`?x2XUmU__8Bti^$IdFr9+ZQ)kKiga_J&_3t^dj9wn`aD0@^qsvdy|e$_l(fDgd=UFU4Cej#a)i>P9#K&8CD0Q`+&T0njg2wE}{N!2mZ>0o3Ed{vWL`sYY71kyBdrLP&GRAwnYMJAu+oAj-Sth&-@C-<jJn=RyK3VAgm^P|Y80r@+i&975E>{BADb|9sI%A<6Pc7rQX?L{JbhglM8*P0;IE}Zxp$d(F!rY>LM0(Gd0(6vU#))Pd@JOJ;vYF^Vy_$qHv;CcN!bG-BY7Da`i7V*U*SdAb^5tXpKB2n*<K@I^23CU_CtC5UGwi?-LWTVk^BD?+xwzFN8R|#Mfn?=`q!LA1gR{7Ff?+4`a?L^heZ0;8Fq;kp@6I;_<<`5qVqSEIlDgvUqnl**YXCeTc-@6rg0;h-Q0*vo9SEyh@?IzT2Km9!G>ab@ON`k-zt8R--E|NO8!9weztCmwQM(Cm|RL96!3te=DT7ojQ&_z6wNZnM4;znfHjjIuj1YA#6qq`d3^u87b`F?TyyS$cxLA~u4|HkG;2GGrK(7z|W#&2jK1*#S3uP$S7qVnU<3}UP&0GHJ`Ntk7W)n$()K2S-nNQ2r$2Xs*KC`+V1UHrMax^4to`-(=bj|38pAB^#7lJk@UMl3ci>ywQ&2reTAoGq-}P^G{Hjfx*z4LL?#KeOy9AJ{E!P3v18v%D_|$*QgOm1fPL8kYC_{yWQ$lK!7(1fYHw@GuN+7{L8w8VBg_7)hV}N>8xUq-*MQ&8x6;j{<9)CDH1BGIeA7n|ff^*ScDOlh*Wr7{4)S7IX=!4Ro~|rO0TT1>J!9t<gS4J3dbO`hgJh+j!)jba~w0oQO3W;h*1^4p`0L5U&A6Rzk&)8ApSvofcpVtdH;eM7V+!3$9AamBzq3cWq6L);O3ZbkH9e^mXo0F`+Z+5K<f66jR@rK`SDf4#~N|LDeHM8E6$hN?9Na==P}1H6+X56zxV&SvPY6!1=v8l21z<LLz`4+9z8hB&$cSn&bi*G-|7&h*}Tp!%7uANs@q>VIWy8!)JsL6^GJyI)8lgsw0zt-#!x=7n1hTyn|bP1n|j;2$9t%I5IR@v%Bty(Mmnl;*m+vLNsP5O_Hh!^kxHx-m^ns617_4Zc@I6A6(ck35dEzrOaHlVyR!%$wJZ`0r`#)3<aRTXI{zr`lmo^G+7eO!q3MqQE`M`<+K$7K`I~jm!0CDN%uMLHwTeud0@UOG^rt&MHDnHuc$EYZ#X|!-y#bgky;!%03N`vf5<>D;81ZkQAZZjoQ-Ho(W)fbkzxt;!@Jiws5>EWWQbWLE-T4`5CHD)l;q+Qp_b}YsOk9|5gwpqxL`f{n=x+!Mk{?ZY`LWCk&h%N<l#hy5y7FR7J1}|R3}oc2$(#L&jK~b+P_txk35x%v!FY`VVR!gyoA^tN}hGEHD;`O;JP}>_8ZuXzS-YlC1BmN>~vS_-;;)8_fUI@6}xQgw`J-Cg1rvFh|;@9Oe9cN_SFK-_u18#?=#CU2=?OBk)b#G%AS6kWgc7sFl!Sy3Cgq4AngU!O;BqbKMGfQZiQ0qn1U{*SO?`-A2t!oM4MDc=uPk#n8G+hO`&FxYAhAmD@TY%lAR0(rQ1|yYuekb++xGVxt5we8*&tJ*;K5Y;yDE^5lB+KP*bS-psEY1-on30s9{hi=Yp*QQp;e6m4MYiSJtt^!0Xl=FdN4$@f%0;*>5iU&1b*4dbK_Y7_y}i1THuOz$=rSR<c^fR`j*%w7%I-R`m4+>n~jpxWKO9N_HzcPFZwNkL;l4+9pwLh9E4`-0FI>%j+HXWGRc^a`H)JJ;V@%(D@97)EZcgDqB{9YYRYjiieFi!K2V^r1M9jZ}Xt9S>Bq(rMEz`Q1`2|X_$6IlAQrWt*Tw9wGxou3c*f>VsO!2HV|TZDPhf2aq!!e)IxeykEQgQ9Wk>+N6f6q5i<*L6rqbE>6JqwKGI}X3JLjiB(qjX$R{nC)j~p1YV~^Inl51Ns5F2$ohq`rDnm7F^>RFn+zjK>wFt?26wztpFTFX!B*z3UupyV<<f-?mpQN?^Z^csUa?OMTs}&+PJsV%ZQozKz`eM~3xcZ`KPN;dI?t~y9Y0&;gx`}$I95f!<9X0+;Jcn4UZRQGl5gWchJA7Q;Uym%>nvKMOMUXYclSquxnb6>L?|uoQ)zT2VQHaKulR*hGjZ7sgYu;KcTl2AM*ouutA~Ht}%BRDtH<!D_?5r}GX(g?$?8TG4b}tBv;Fi4FW_jQVtPSKTrs<oNkEY<fEs?9;hZ2NCD(h{oM|}%)2er5AcMvu9y-EZgQI+cXqETm2!M7jr+X)?{gKs`~LgGW+sD2(LkFrNiB?3P#xg#mjUR5S!ZB!HkiFlTkJ%c(gv(_t$JymP3qSz4|zG#Op$9dlG*$fouYzJ<n6zk^{AG(T+yrTTV=nc8Bk`F8Su(DUoUNL*c=Bjn|m2A*9s3>RJ@8Dki*a0CrUAAPWf0pcY#*&?$_c9!JfZWT;YluX{pHIBY!|EL~UIcFnM(hlUj#z6y==yib)Kr{|BTBQ;fbK@P83@)J?lZI|_s<#4+l;Rto!hHA+XZ{ke~l(CDno8z9E8!;IwkUo^wCQMiPrHYN;N0TRufo?i4$21<hqMBx6h?FlQqec)9t?iM`>J>sw;xaAfH@Vr1CW3OcT!hk){w?s|dKa(v|%KGY}u&Ve{>w9tPdZf!3`iU3#I9f~Atd*;(B(&LE;Yi-=YIvl@ITbnFX~S(Bw-dn}OQ5|Y%YHpm7Yvo+1s0`FQ;8qPFfSlfhQ){rt9a#_=Z&)Ob*#-w4cb?>@YKX-}{wK=;%DW#^wu(_LiG~YcM7o}?eD8xo-%-UsTt=~De7NX&?H59_pR2Rd(gUU4~I;37>qC=<!UyEjff#|s?6yj*GCkX}BC23k_;I8DeU=Zlo2W*se5{OO9uzAf96m2fCRoXN=cp0cJ1ND|pmqcZt9W4=KbEVo`sg9$UZpL*JA^`98e~_FGA?g74fNlNCUh2M^-Is1eQ>*jY7h3pcb_)fX53HSczZ=nlW=QKXbYMP%gh2Ecv<W1wEAaOiVuy>!vH(=(6_WATnNj|Vu%2VKrjO04E;a%-JyYx77X|^!4aLiX03jQ;YE5cqFX@o{Hs%Q7BD5_4WGWYHD6}3^yktgGl?kIH+J%jT?FFOEWiG=~V-Sjr_^U6B=I2rJNSduk1dn9e?cAgJgR%{ZQ@UH%gKSF8LXKun(=6m@_QcFWj%H8HEaYgm#n9-7OY!D_k$RPcX0lRQ_J{`+t7uANrW51tR}RuKCRce7+2E58zTO4BQ#TRm<ws_Hz%+98SU4Ca!^@vtAXEr0u`gY*CuU!|Vo%Jzbj6;Sed&rFv1ArK6?#H0m&xTa1-VQ<mnq0)^0`bwE|bq?3UZlzF0-vwj8v^6q^l6tG1IbaG?n5-XQaSLwLcprkKV+LiBH3wH9o03X?*C;86Ub+#)DQPQbj*U0EXO8+ic2{8MKd?ik#po1efH!Cn*)P-UeDLHg6MPuUZzgTcR=QO<GxFDr28QEO$0~+9sEXR`4?!F=SP&QWmz`lhzLh&1aR$gnI8?WSfX3!h`a&Ro$dGwQ5O~+bxGRDK*tVgnri|3tk}}wkrmb6t7sEQ1wF93f1O>7(Jo2u-LMZx@?P;PiGH*?>EpK+G8pvMZZnK+C$K*Fx?|$M`Kt3Itj&xv_7Vst5_!`iCgNuJJu8`2DLV&^{hhOiv^my{OV_`6%kd1sy@*~fU4TH6f8JBUJv=%Gg2Qf3KTWDR%nNgb1)+$&=H!}WL%K*W@c4~f(Ym}586OVU$<mgLrN*Ir@SPA4Z5C3uhA}=b<%pTAnP%W&_>(NlTaRPiFL~Nupt@NDiziRJ4rJefvHZG(X!WBBY}C*dI(EdS_xCZJa7cuQVX-ac6BF^xLW1}S9Mff2m#e{BdNK{{&3c64ajRX7Ua$3{(&Q~dc8FSm$RNZ(QuBJvyPfX+dvtQ<0<>&2jKorDNB`s6$Zq*ETNrKiAqYzptUbp4cf~w5}oB375=iB4VaQk);>v+Z7IKMMC*w+1GrVIG)hdn$n!(;vs7f41fsPeD$Mp6ai`cX$gAY1C5e{=E?NsjQ>!5n)~uIx!|Fb*crE7fjOkuj-RAFz2HR3gw6^J5F|46Yi)0O({MMw+zCb$z>xZoS3}oFWqU-)b-3fIs1U6`JTHv*Y)f!G~c&%x*rqh~E3l|=h76Prch|@|=D0!i5gU(JXd#z%%iqk4yt6Ht<w5r##Z@#-Xzli-zdbe7xDl8IcEdy_WI|5?8wF8}P;4q{q|7F85HJr!Ad7Cg-+q$o9DCAOMYhZUZP>|E4bYCeKas@Gh_*_-(zN&()s^F?B_^P_rFpZY0yWr|>NtKpxvpO+zPGO!yHrSOFZiIO5agf;DJcw=9vqW!(vPpjj-xe{aASHnZ)If^jv0B4wO(!zF$T?1ZWb7V>ByhpW)j9065Uy1>!&*)}G~Ycz>9%NlanThUU2(bZ-39|L7_h;(;^?+G?0H;Cjz~2zgL{2oULOvnmuX!SojIa$Tt+;Uw)xQ>a}vuRuk7yeDzl|jtQ^`s8P>i`Rn#zAd0vNR1IG0hOIr@*8T37jd5DJi?~Nl`rew_^V>zK2JhTq@fKfG85}JWPAnk{lY0C-Co@!eQ=Qa;(RFQJPq+G)}beVEgDiKG}=!28%E(&cS$Yy(!5j5p*V=dI1-9AFNWhaM;hl%YzW_KI!u!@5%v3g5B6LeJ;gwu)xV>EY{A0rw%%cG(ATb=Qjgo8o5E9s?!fSxKY)I93CS|ZqoRGti28LX65_Os~BLr)h58Bo$v$N4Ts!v$k*^e<{AY#e!6U=xkVq!AlXBSmv=b=VbAAeELiOP6OcKdS%YOehkzr<Y`#cPj*P3w?(q&u9{&;kyls&wgAs%z@blo`5d#Nt5F#`_zqOpSsaBXf+<fnZ-d_^t>DOyU0hU0JkCPJ*GO1<Bm;oOyC0Gw<5y<^`emIv#W$E&my(rK3Av`b&l*k2v>O@1;r!%Yko<l8^EinbgogKheb=FPo9Thlng3fs(2~zQsAYgHl<?nIiajhyRj7ZYtMF0vvVw$+#m7gxs<!?$TgpHGT@f=lvd}=+N5Ibq1A(n_J7UJD^Afxr%u0!-zIe#QQ29=@(a+-nukXF*fK7ktY~Fm_>1_9a)O=Qw~1Z@bXAcEHW^6D8=4)Y^+v1*VijDn{%x@pa^vN*dv=?ds{e`=k4|9C3$<8CC+xA8Ff)Tw<P`nvu5cKMi5a2s(MDSlf%h>#BZVvl?Cs89bdSkWx|>>o+=$c+QU!6zImwP_naQzX`*@1WUsY<B?R3cqmZr2jQq0Ot&$^3uY)hA0-YdyVw<<Yb8>gv_9c};j5t!WpO9U6`wc}1sQZxVy%<M{%BQl-HG$Qt(gCs|!dO#^YjRSq%tG^{{mcpOCV*9NSTRBTgjwb5TV}e3(NlsNB5z~x4fY5^B(cB-fWIGv^MuTm4ka;tg42j?pn+(NHGN39eQv%q8%ECA-KgU>?3A=;EaE&6-0Ap|KZl(r3mz6*c0w%*lcSURUTZPxKF0W0E@*3{L<fqYbZlb+AAYrdH0og@_j%Czxy(F9fzyrZ;KI>p2ozLLy0og(C5Z)n8G_#vc!|bM+LMO(y{k!aziiq07AySXOoo<m3qGa5*=b-KpSTvfLKM~S1b550>nRD95gkjjK`d>9{E$3GotC^WoQtkWbK~aNevs%qX+zXkmtfwzDLQ|#-3rD{ZBzHBVUt|jd{o}}?mH_a6XC(p6R9ivdf#W4f3Te+t%b!Qno?;|{4Zw+j7a_&d#S_87x!9$Kq&LOMBHe7e0a~>PQ+$wCI`a}`Ou}SNan731nxK7J2(mncb&xpibdXH7K)V4tXqX7sX{t|bD;}1vJ?kOm+Or-~HJR*mZJWk$A!PPgxf{#NnwNv@<)rQKWkGn-8Wp5nlPE@QlEY|s11j(9sLgDqypeTN;K;y~_+hfhk&QrZI5~E;qvh&nvx}_RN~3IxKpI(HRDZyBl1-!j_Sp{7RivIOA{9-qx|!-#FDro@1WbjuV%+I{Z-<$x<`3PnOzCKz`kP$+O|Jf~e;=(Z2!97nlB&~GonCc%^~8VmdNJ$plE4K`x`!h3nQPJVS#*jW(KYN5Vuu~MLH<d`YyA*tUxI*E^12lj1TKJmq&sDa#GzxrrojeOY(T|p)h(0Z0@!CczARDks4LW6{N2XiPe#`Fv=KNhuv){33@>6lV&Ous)tXjouH;lPyCQ@uc-^qIxKOiXHQCS~*`aH1iu8LKJjf+!mPu2(=^(bu@}=D$u{A`|&ZH8)-OOK@LSiZNprNF&^wNALGlbR%I1R(r%6L_5Sp?rB#1Gvg#6s#GA%5%~Ar|Z&A%5%~7d{N0rNcvmzoTslw2{s!qiGbMJ;Y<r9^x?cDlx<w7NN9`r3nkQfu>m3ulIJUwWg59*98624nq{;DAD`19PkP71k@VvKod{Z#!13TYgx~nR3@}f_UvigLB&gnzJPT0ftpjl>a@1e3OykT@Af_iWfRnn&`33prcpGe*P02jeJV+*PTs)Uqa|X-L|e0`iW}cx5{JyDuBPd7U$>Vr#k9${W-mBn@~xQ?qsC2UtdZ*vojPR2qy$+FSPNKJET1ZJdSYVwaG6AVR6)od8e{0*Pqv4~sM@$%UQeZanXSI!S6}h#sdVSl$6rpdo!WXD1M+6$@;-gur_cNJc_&|-DT~EKLTjT|SYHxa53%%jkl2qtNO)5{X!x*v@cA=nbw;0#viP(XpRnQ+R(!&WPet*mC_yT^Penie*iJ3jsCc9k)?F&lorGE~l?X1nuWf&eg4|?fDrwL{6r7BYP?0%gR7FBNIz@T&5c<7V65g?LB6w8$6R4R{rzCIzPL8?}y6lL73rP>))*SQGt~(^zB51VwZ3k9+fHT&+T@Nu+Jm{?h95TgH&1MNa%b(PoKf>>=FiNtTZIr!K@koW0(s4%H9=U#G%MPAA$(rO7OHCvdtG|;fPAVu0Vp<AZw$nVN`W%Bk1cFE}xC(6{^b9W-yO^k9jv%*?7t(8#5{Z!XvKgU0(vm@$rN+x-i;m0~0bK@$trdA58;*$OfW0`(GUZ{tnD8FU0psxSG88pHd;somH9#bXPuo9IfOeBb$T(zD?8uRO5V>?N3Hw+r+GPg)Ug?MDbdJzu6O7}AbtB<0;h=G+{hQEc7*G2Tc_-Ts8F$&?kZB1Ye|}_n!emdPFQ8?0UWMN!V$1O*wGToQPhw}SxyA+UlW6>i3%zmk@?@^@`!2inf1}1^2(^{_Eu%<pqTrawLg}~QF1bm(TH_Y(F78!|lP#}KT=1R3y`-Rwd?kRfLy^QDVJ4Km30YQ(&5EoQo4p;Ci{4cU2l4rJcGPj1Sjggpd{uh>xvU1P>pbB1E|;n<97cDskpor&1_7HYl4&ib$&I$^gC&6tz=?ntF-!Br)^uiy;{y|>jZF{^YS4O|Y$ycTBI7JhozDvix~LW7dRp&3tJ&LFMX~J=3a8+SCgSowrwglw<;VYe-sdh9!+HK0NY)$C?o9BfTL$2t+PCu~@W6VidzA>HTbnO}NkO!;cG0#H!61RS<D<MK6Hp$)4TJ6>JaqjpT;(<LFzZ|B`MFq^kBY%VID^kt&U%8>P-t6UkQxd>>kU#vA!z+UYIqz<59>RO89v1l(}h!96tUs9#Z!`N*?1-gmxGz2;QV~#^ZT**b6|Sl4B(WT7!MW=a}ZCaAd3z%NAct+$Pxruek?AFXv3;A&JeUD1VKWSN{CVkQ7VJCJEIr5VUD0m<@}NhlH4%vAaC0v;q@SoCtJLB30V;0D_;je!HU=9Fud;K4;;d){9*EzwGAh4G-S=*KF(vWr{%6)-&ptv9Kd6MsS>w){7)ss4-NRIi2=_w{z3N5fOs38_RG3a{sRd;b?}ybOKGQ5hgD&#$j2p>@tsEdRS{E$b!$$LzvD4pkoBabO)0hvFpKaSO(M#IMj?1a-?XCH5v$g-yhK9iTt9fE&?*g&XUL8+(P<oZxtvbki2?6^p0<JD@!(vfB*N(=Cwm1~aLo$k21LU7r15*ntnnQ1F*23sO9D>ILO=OmuNhcB>($=oVH(~b*Y~!D!0!muL1NK|(b^>CJ(6A187@mk2bV{;D!-lsoBVn%EGjdT{A2fOCGmKdbQ!xgzbb8k@%(Te*dmBC+1AuuoVa%;$14PAZ%h=9WJj+>(F%C$1eALO{t60KgxK1l)3=V|Bv9Wzz-T>-EZ758aRJ#QO84>03>!~4iLF__a*0=L-&GKgZ4+HaW`L!b5VK<`4TYc`OKB(s?N~}fl@UFb(vSt$n8#keXV`vo^fSx*U5T);hq*<tJ6Ky87OuP$6J`z4hy&j)Z|Fc2iQyBpAOwOVVAHew1?=8~Q`vlgOTf#upj>kgAR25bSBje{Gl|7Oo3Kf;Meu9_PNU~Dx@EZhdgSEb+}kS#LesF@lMn{(c?>~w7Q(<QiLN-*p##JEg)I<lUJ&o|R2S>54wDZ3RCTq_^5lutfqj*nM&v>{$U3kK+a;b))6{wi9yz)|NY!CP`nZi^#Ur73F2lN6lTbym4#?+Xq1j|G@Cr5;Gu*4{?z^k#Rw5s7{1<k)CdoiAN-|RmX@~~vi88_2nGavUu`3~3<!!U2)58<fCVb3{z21XeMzbNP7l(>F$XoyMzG@#0SQ9{mBM_V<_&x8CtmiVbm{Z2nzS|)2)`kOHB&l<_Av{;;7lLpp#6Nw4N|2xu#a*Jf%PpYPnub-!9lTix-Yi6K7NR%H5Q>hwUc*ZfcMIZfLEJ5hyG3y~k;NV4Oz5<KUqiU#VIQXz<Q>?E=J#2&M>2}-vkI5xcQEqYDTVfl>MR5!a~NVlIzwB<#D&myQhDwJ&uj@JElnSM_vk)09V?%3R{P-FOW>eR#OL-Z3`$+Qib~a^)uO3ukLX<Lx{zy6r>lnQI(GcIeB6BUDlfVM3ZLqtF-6Z1k$&RjLTov0xG$2rx7{C@-iFnKRjSXD?X_V7!6SP1yM-pNsOBqId|<@|R(xR9>s6;$y<YQr&FM9-2VM`H9yq<~N~Zc8SC`}JvsY^<WDB(V3|5!H+PzQ@g<SBy9I7jaKJ;DnOx9DFS@2JF{Tl*(>AgfC$!_w#u3?WL$SbW9nbz=8h23Bh!>3$fy|9W-O2K9Xn^>Q?utyLgI3hR$NW<mPHOq#f&yK3IQ%}C{^nf7CztO^hxksWIlqg=R;`A9>$s9=*lB^nXL`CK(o2@8?P7ZOy+r7mN)eB>$%W<==>cxio)zHn^wsg^E)R$TLd|gB1bXQw8RJ8>!XE4WO)?xFzjCQU*q}xL>UuW?NG@4kgB~;aJ;tp%_#e?^5#RKJx<3L_8$(ohdoeEzvH+4wrJ|-rm8k-ZeZs1VyG8|22ZZmn&5Z$e;7cV7(L)PG-Wogl~AYF5+X3c_~Y#_nwjO0-<rfWLinykNQlX8q)p5*xKc{GOS1f7EET%>gh=fEsV@vtJ3xtWb8U&&WI5?*z4V35&0<<}oGwl@rY;cnO@#LdF2u5CnOZrDV#ynjLG8$rW88`gA+ezByYft?dGF1K*pRBiBhZM@Md!!4bxDSD$jM8wN!&&9!6k|l=E9>DpDFAGKX!JhjHC4+}{v`XwSA$DA^2{{O&03QVeQ3wXz!=t;Z^)7-}QjeWo{>9q4>f^;B*bNShi3DCNQ0?BfV(`$tgW$=vK(~3_9*A`>27wrOu@Q)kNGwS340Na0oj=a9ypVK5b;T?$Mq6dNH<y*q(Cxwzz^<+f#h=<Jmf4O)F%IIbdR&;b<TbN>a@pUWtmv5$t)ImgSuZ}<Z01nq$A4h6%GMx)6n!kd7WSaR^%jY7MCw(wC|-S|G6NTbudC#X5%j&sKwcbsnO6Bip^f)yOsl<4O^jjTa<Ww-SWWhVuc!O3hsGDso!q?-#6S>^RCkDE$!s8A;n_3{KGW_$(>|i8gU_`4&$Q2%ms<{yyslvI(7o>D$>l&ddtLfYAnAC6?*#mJLe~$2xwUvhlbGO>0RKrq@JWFGBp|5Q;OaFxRGWNl%U*n^(>M+lkD5pLjSP8_9{!xhRnlTh&+5YP7ckpvlgWPB2#p>Ik+Qfu8NGZNI}l>l6p7(_%7w)Xb0j&Q1Cbq%u}@-X?2`x{|AR{Xcoq~e1!+&ew0)PIf%S!Q`|d(h9Le}iye!oq$TTc8?i39aK^o_Y242AuWU++|pP+Ntq8zp$hs4wr`@(8rki!<_uthm+K@NM6n||xs84f6TKB5c7jEmSwj$%9J#~_FqqDUAvot$^uU^}IQODbFNeIu#*XmClyeM}p+0H&rs5pr3x&CVoTCJSIBZywL)4^>*9pb;gApgg7fpjTg`jBF+G-fQr%w_;)4_pxi(nvtZN3&$sJ%i9q6ZnZPjY~Q5nJBNi&@~BVBkvz_~ZcD&<PGdvueWV_Lk`17I<tUN1`OV%Hq+dt(vXS(y42bdx?V;g}aM$rJb%sNLEWmcBdWNuqodGPNHip_KzEG~(9LQda_om8fR&bC}x?F>7xJP{*pPjda@OnN|@VF|I@cJctuuz!wo!#c2+@Ia{pU^f{x{V$#`RJ}tq9Zi*MH7--k>*6273of-dl9-oT5J(7IOvk;cY)z!Q@tC4<&zdx>t`~tJ^~M%D>#Kzc6!<BSvR?xp$A`C>v3nwhSh9X?dJSU>>Ju2$Vmo+*3<xgwPBe23aT|Zu!tqm3&k4kWlgNUUnrMJFN6q=2+jcV?ZOtO2<8Zu2-XO;2u3*?QH~}b92EtEO>VPgjHgMGhDEzv<^pGFF*Lvu58$|O?XHqinME{*w1l*Vw1pHRI<s50U*@B@<WQ2_FJRcXbKB08A1qojN9rYl^$+O7Z03BPV*B9TW<JFJ2lUZEBsn5D14tfk4aBo?c=RoT%BGO^<W#$WK=0>C1d{O9-F-2GE^`ppazsqveTSrEw)L|_Y&LnzofP-+HYt|6yt!t_sBShta_VaH9j(6Gd~1KB*9c0pM1tlT^pkFN4?1sUnlb=iz~BmaSgql;Mxb?eY_-^dZAx9eA=}8Jrm?xnF()waWQuM95PsejI*W^R?et7)oW(W<S*39Djql1biCh62Ls`Y(A!{hBp%#Q`1+De0hC<s~&uS<Ht@W&iM{wYc)F8%^NY+Lwy!|3Z>`-NIr7>DhX}5f#v|GMVn9W@Vf#4L5&sdNDCAGUtbN6ZPKFvK!bB~fTj`AtJ<#XEjb5aN%!DqH&_$(2uVx^E2T^!lPk)z<Sw(xCMU8APuijSeV7z)K8oMmljJ`aKz$F!15BFiz|g+|@Fa96B&1drS@5USu+!Kp&@iXbY};e#74xDf?6qTr?vZo1%R6x<Ag!|P2<a1X&FKDZ4{aK3ssSG`+Qy<1eho3F{u)#R3=;G*i?{F`m=&GxJu)iL2u?QVx2wy!%s-%2mOB3|}_D?xBI(5z0g2Aa)DwJUYDbQL_R=+4pXUapP;dq|MsAv%{cp5O#Krjf+#kspE;ucs5O<%L<amKRD}h70Av^i>LUbBa7rM&8o&ohyco$L?h+JOJoW68Wx{r*S%6^P#(J#o!@(c=*EdCluPY%hpf`+Ado|A!xg74X<Dh@|S)7a+H-EWF<#g$w5}uKw}*`luMo$4hMavbCBsAWjY6$F6O54&5Y$9Lw#2{LvvaAgC@)x6mIo}Tcg6QLE+Y@aBEPwH7c?i6j_amtOiBaf~+*3l@@&mEy`aD^4FsLwIF{j%3lle*P{HjAb&l`U-$XzQT}?AzaHeTNBQeP{(6+Z9^|h_`RhUcAjlv1{6UmIi1G(P{vgU91o?v~e-PvkqWnRSzY*kb`23A1D<jCth_W(*tc)ltBgo2#vND3K%pfb%XJtlNnL$=&l$9A|Wky+<K~`pzmFcqrpU;Y5Ld<7HLLun0BB2oUS&>i(`m9KJ1%rVA_<;aKeLe(zK16*!1bse4eLe(zK16*!1bsdf?YW+j_OQ-OyI5zYU6V7@zR8hQ<E&t#{09<xzLb5B2~m#;L5~Shj|oAK2~m#;L5~Shj|oAK2|<quzQ=^9$AqZIgrLWSsK<n$$AqZIgrLWSsK<n$$AqBA1m9yq)Hy=XIWmK31%vzrJtjmwCImeuL_H=1JthP_Cior`qRtV5&Jm){5rWPUqRtV5&Jm){5rWPUg3b|q=Lk{f2tnrvQRfIj=Lk{f2tnrvQRfIj=LkXP2)=WKsB?s%bA+gKgrIYTsB?s%bA+gK1lKt(!-2C)a3}kc?Y%XDvQ*65o9o_B2Q(8f=fE}F%Vc!7f?6pc;tq{41$LXaXY7{=56lnBrPc#eieQOg3&Kng!4bfmG_=cp65VW{lRL)-fRNqBW4N!RI9tF9HqcC(s1USnUl<y<F9faI7b;ep>=}^r0&aFwvQjApQpHI%S19N-LOJ0-V$uu$mUD%N(3X>ALosC?M9?_#-%xw;XK38`bM<j~fhdg-q!EHN4j<l#!W%(&BMc9px@zR)BH0JobR;?XNF*DI<<Ca4tO~L&!+i=)Hv@DWSZ=A&g>3eO4OE((vIXOVcxACVaxBr_w*$Ndd-;8=D%y^op=N`3y8^S-Y?SKYdM07sbD^|HxUfg+E~2s>=_+-!aY!1bAOGuZq#j7a-<7We^GoMBMt7;WR_?(XK=#u3^h;1og|n1Z^bAd!N{Z6N)WuZrf{LtTB33N(DJstNkD;;hyReGI+6%i4)7k@WsO<qcmBt=$C%qZT=DH1mgb+Tv6~iY)Q2DYXO&3Xbk@P4$@S5N>;U%w~!fIqu+1TcEv;N)G-I~h`^0OsdEW22Hwz1-pvASGcGa<H2`Q*Ja4|bI}bo|bK6V6s3bmt&Oq8o*OhuyuyK7zbYuV}kkESgi0X=<hdW7dWL!NWlA7+*M4fWC%+t06GF&<KQlUENUCEt-g^W}apo>Nay`XuYT2-^2?<`8}WP6I!oN-0HOKz^XAd6a)mw(yC*jZe_p)173s!dmaPG)wR_dRu4~5c4c?O&<8e+s<}N;5-F0M4Be|JSk9pAaS5nXz(gkRh|fpxDGfdkEYjff!sj0w*|1R#7v+c|7(T3G-|{0TtWr#L*uYcDWH`)*XVg3FuZn)1G}KQsIi;YV@)}wuC%E=$CJiA6S;ML8lr#f@Mppx#3#TwEJFq4Vdk{<au@I7<AhXfcakfE5crHBf;f+9SgknB(Gtiw*7mcB;m|#-O6;(}vZt}XxCvUE*zeaJ=s}M1K%8viSDys*<sfXtTm$^^}3-My2q}AQcL=5%yJc^ys-eEaXo(7T^b;|h7cPAek^7sxha<6U}o2ps3O(rxPvkwhz7bKAo(pTj%yAv8AXDxyVqC5C>4Ux$A0ed`n6Agy*+ZQAXN%V>URubV<5UoUxSA}g3KyXQRIn9~0+Ay=cB<4ZkTjDZ!&W100cT7AcoIxF?JgHJp{IA>2T_)N{`sL-uOU#v<+GV~%@JQxyyOKJrofN0<=HjJTz%B&WnGcW)NRw73ymkt-S9NIn>#2{~@0p?bbPwcx`<^vSZyK%H&`cWLUsxhoBiNp+m&<55>%J<6CE1kQMu#%O|B^+SQv~xVwmZQlh)>XxC6cT$#B_dIy+yIZD>*oyLiRRo6xuDhD~Vm(<i7j}Hrz6AO&)ENtnaB7F@5m|Gki+-9T&<qE|T%FKoBDQIEdFaUZ_Kaq=z7jn4?32Y$fz|!(MLQ2i>m^t`i^KDX-VX6%%51U0g#UXxGIx6oPhLTtgvf*Tps5f@InwhKB?)$cBJLl9*i(S`OKzwHq;f${E*%!sqy9&BTFE2-p;TH79R%qN+_hP@aA|kS}=?>BhTWnoZ+c+<+cIFbPLCJe%33r|7FKAM6nv4$fA<7WsjyG}`fkFO$9?9~!EnG?ver=5mfudR1ZwXAsymEVhIZ!e3CNvzjmOkz4PY6KP%~gOj=S>p^fqfei|LP<VN4%bE@Qb&Ok2Ma>_#q6#=&BBo8myn!7X$O9p(LWOJtgKPqW_qFVXae3Rs&3Cb##bo>K572&L%-EaO^=Gg{``91zu0s!YtBz0VL#tx@%w5+|`mTDkYtbGh2?99Uj{~`b$u)*bG?L1~6Uc+@U0Qu%5k6@du6aP~N_`CgUYPyCCwXCxBy%K*iQi5D`Qt~}16aNYrU;e?dB}a?UJ^bz8n(-2hR^x><_o9T=|DIF?Gb5@NE`1-m8Yti`4H#3F}go?FM}406MEa$2S)&9BmQ8u@ZB&iB6?R$AIMkZNKYIaYNs0vPYE^6q|c2Fwa*Pspex_z+|e&qoV6iCe2#Y>k$-y0S|V5@*aNsvRE1D@`DV|0yd1U%Zj8<}^yLxP-uLM}5Xd;}V~S7p%JJu!uZke&xnAN0Il~|)O;<k^WdH7L_XXLle}2hsENJ?CrqnN%UMQBTW2vrq&?tFNo^QnHpj|EwFv)!9-*$|SEITQ4%t)at)GbLax~`XiB@rSstGMW9)o(i}I|Vk{xl#5M7!tZ@R&+YZ^dy!UK9lUS4$QB=ey~QcNAN8KTqcjEJeV~cKmOO#o++yt1{3YMlNqjYz3mWYxI3I>{tgt^vpfiQILwF6?kS#a7Q+;uRfKtA7ySyIP&2219xNL6NV3P0=Ik3EQ?rN0GB$8tKY#fq^b}p9MII|zx^L!E**3izLL@nI1X~1q3^@%7LL>>1WSFGkC71g|c@j9Ik4E!_O9Y$X=Hx!0d!+;uVkMVh#qgOlOhI_bhnIrz=%`Q^M?mmr3BoHryb^@h0@dbKAwnl5`;78~DT3o2dVWw$Q!fPJSCwU4-1EoMZ+w5CQHJjwq<-iq-~L6>?P=yg;ga{k8R}1^Ka8J$MttJy^*jXe0NAJE*)T_v;~ogcUqxRqfT+5N(PvQNDffE|czIPe^<S{7I|H$4#nxcXiAi?E)`-#g2WDto0W-|!a;($(9@s?Y4tuv9@Gs+pXv4MYF*ID&u7e5>qSOo@F@4{b6&qX+ax4ZVw-pzxcm$7}`(W;;BjNodXq1z>bQs65!IW1!Jy;@W!t6n^yH9p^$?o<7o%J&tyKP2#QIMHl|6`_?`k3ieJ!Ipaxx1;$)-G8ysj3$(4HSZA(b7O6XcjFE6oO{a(!e7~_Ejc(<@4DqpUYnPg6x&gXRpvfmprVX&vW^Fp34{HxqLp)<qPs$z97#z$Y1vP%TfMvkiQ&dB?no_QC4!0l^kUy2U)QvLO0VVLO0YWLK&J9p%0ocTTo3}P>jtNV~dKh1;yB+Vr)S%wx}3eP>d}q#ugM~53=IhmeQlF1PxB<QC5OhsPrf+LDN)vl$D^pDiCA^d{)rY(Vn;!34Q(`$R9-cgCKtp<qv}VL6kpxCM4q^T#dmAsH+PU5?c0~V6k<;9wfwD?$50eypX(E=DY6CYEj0m4|BZ)!XCpiinM=Nu<PRyOp4egk)%7aT?a7gY}zKJa^3@63*~6^K=>>yU+EqewiQtjFXGc-uH|!l78U!3RZ8Mf5cBE;f=Br5$Xi&>cuPUqt4sUEP4d^veuMXTm)N~J`O2k0F1>4)yJqjs4*qq*d%FFG_jHdP+Rd0i@W}GTy00$&G%OabE!o-wD4o(TnDy?4B=CUohijk^G+u5El!DsJt${}n7q$6jw7uX)XgjpnCeqCCIpsGf;TiuO$QO#|5<nOl%2nVCr`VoQ@C;ii-hIooNajQ<@@kpS&irw(Hb9^98Ks<IjnpB6KIO~lwoB%+iSJHwK`0Sy5$w+>pOdYpOA;MTTw-@`ae^;2ypi730Rfe^FG&e+NzUNq%=dE6evXDO@)@OQMk$Kk?VNFn^7SOcWwZ`(fH_~Mn2^$U97}fA5LmH%+kE%JY1&<hgpiM5x(Mza=V#S~kn$PG==Q(6#a^&_IrIpbhZaLm-(TrE4%2-Sap}EGq_^J!*<1P-mgck%z52L*+PC4t-XI`$4%$hU&y9y{we_HS-v<_15C=9ZiEXNaxH_^EbhQOL3%A7fm6&%Fa$vQ}n+avy@L(5bXa8hFPPl-@l@BsoKAC*FC)HSOXbSDXtaDv_`5+9+2Z97akf0gJ%}@@XLq{^{R8O&Roz)r5!q&c$J*-`anYwi<&CocN-cUQ0W@wyB<7pLp-bFJZ#)nyq96n0~tA-_rrTAD%6ibN$tU-X)2Uw#3d!XCBZjW^zJPi^ZW7tPu>i5_woNSmJ9Tz;CgRffEdqC^SWqkD9n=#A#QkZ67mP7Lk#ctMRa;k7(`9vatj#SFClgv(X&R(5@FT_lHjBKLxDJE@YIVH+$SD_sm2F?Z~UwK4%hnGl8m29Q*aA>XN%ZgR$&i4k-NRyFq8_w|h|Gp5<?+-19;~Q}t31^ARB#2LRZmU{m_{<TMO^Al<1{Qy|AjlR4*`gp@6r^_IF3Ht{ALD!BHO_3avJ7RCx^x`QY$urQlDAmqI|#NBF~hv~YNa4PbsjdXHWqxg2zCosMpWl<VSlzGmw`#pVkrm8$)$4bO{!L%;T#PtT<1NSOVBd^Yf2r^?4=ZWGL9iWg)40S8A$dBjt9?>Q`09pJ>;8{9i;0*hPaMmc~@MG!h|YTGzjI!pXz0JNy2u;c!nkPQ(X<s$gFiK1`pX~Ee(aBUDnc23hqRoMx0}=>h_rf_aR;h?W&lDLa=>oey_CcQkjNZ5H~JuOGePPWb`wTTumsod~bn)VcYwu54K3XJ#__L>?4SMOy`-BAwCVvkz^yuE<OqR8Ay6Fg+_}>9{MD$4XJ7R9*N+Qb26RJo-DRHasJQs`H9e)3`qo!*d4qDYZP3IV2>cUY-F(6$ioW_D^%>*ik#!F>*-XsBoktpT;D!3$^&WP@YpR9Tx(z3x5t$%K`h0`QV+@+6@{9YYF?^)sqUq~OHGH+{==f|QSrznqTnTUrGC=ft>c+!H8$yJQn`GM3%fr;>&eR$Q?nE>X)SeO5p(McLBaW*nD4ui3?8~MKe-g>Ca+rpu@Z@$<h5H0tMxc?r$dy`$SGS83D2qlu{A?$!$}@0L?K8w_;kZ9>)Qy7)n^Ck9yZ<ByxBM;J7UA#&%tor5}2wOfdjWG@;X6g)`9|X;l)GTH1;q>F#C9L&BzH--*<)|O~HM~6@LVf&}vBCf{>x&Lc(m~BPL`_B8lNs8kk)8?%aM%oDN};9f^qeu^aIW#AYORqJ46ycwND^ZbL@|O<p&-mez(f%8&>SS^XNjS~%5>*cypYr8)aGfZwOS8(A}WNZ*aDnGnP0&~n+!l_1vQV=Y0fB?>KwwFOZ$A4LnIXg-Q2?zt0kc+XwZ1=_^rcS7=Aes^IHQrLY8dyvBJQwTw5;6sBTG>AeAigW}~3?Ib^q8K&`EVrXM9m+yVT{o^!Yw0mA=C?KqxG8AUD;Ydw(<|8(Yk`=pDb#7)M!hShdLs!>HzC>Sc8J~8#=R^+@UAv0*trnSdOX9k1UU@k`Fs|UpLNM6IisXcpUj>PJH0hAd}bLUx<663(Qh<TlZQ*lBZ`$nV{?ltZnBH|G4P^XCxx4tWF@l~$Y|qjZycT;XITQ+<tmAe;>=zs2SRx?E0jmqsQ93Y3#xjd8VI?-o7ZbjuWPru2jxG|)dMdCfsjd5r4@<%2ZBeOUh;a$>18jJ10ff9@p{GS6{nZn0=8mXbK-(s;v3h`VC2Fk1|F-?T{Tx8%^|YZ?9}!b!?6bs5-yX@{F+k^Zat@pnBn-GHqso@64G%!QE+(tAJOzox>D0Yyl;-udCCk?AXj%;q$hXLDIT0T=>o&UeUOJvF^cU7>ZjNc)*<xE1~;PMMi3kq%JYb^4480Tn;o{CJu}I+R{>`Gc(szlr*LxcV2PmIPP(u~VRkX}rYP2>iqeRI7>mDI>V+ke>{_x!>g8tW^mi8;^%kkONU~qa(}-VaO0GvG*P}v$<2*+QLR7>fg44L;QS1y&CUpk0OgSLDP@26FTn290NET&lM?f16NCb~qTRRr>k%A2$>|KWJp@0v=i^`1f_$jyrxM7m}pd@qDZ-t`SlJ<RYAsyd-k||k-2pZnPu8F#O=@6KI^1oy{H|#2%>7}zC?d(s!GBhV&3EESx49zLm*%I5tJ=Y7Ht*1QOccDBweqc@-;+nfUD@BaO-|53O>!h<mMF|Ral86SPpw{&jyJBc^pOO}P?1<IxMvwz`RRt4boI)j+0^Q_wlh-91*~t#n&ba-;CeGGO^jn5dm?U1-|6r%upq4s9!ep|ewX3<=^m0D5<&8TlIlMul$<H4Bz1T=I1y(#Wfpw?ZUvgW(x@Obs*5|_VG860AvA(zSkQCaATI|3hxPC#ea!G!oKUaKK`CiGuQ=f8D3?4cswS?R|G<DWnBs^K0>H8P7+opA)_F}W};iLQzK1D<Dpt$es!FRVL{;DUy{mC=Kr&y?9SiiweEe=fn4km;>hAgk(2qd9;xOSXyY)EC>KEbr-WroI|GDG7}dD(~+?Hz=Pveag@Ew#5*g<_|;5v>i({>(XcXzSVJdpWSn_i`WzJFiPyv2ml3n;dtuD*sOffFHcPvu>l0=K?QH8y1zON)c6^`VDpJE4Wfy$dy{9G_u|K3y|S-0j^VM?KWtSdF=+%X|IKssS}R-Kp$^+I|xc0eH$F>`X@P`b-jhjs+T-W3AOp`@TK~-!<VpSUKfArxPP?Y?w$l)$cY~t;vSav7s6~7X(Pw%I;%S011W#X67NB$j!&^cjz4P<cMamMQQS3(y9Xim6C!sgTWlxMvMJlnS|A8-#O&k!K%vaAt5{~BJfrN*8{+P29&C|hS4Bo2XsuNx2%V3ps}h*$s}i=HzU_b^hpVEg_6mdz^%V#V%@qjjnnA6VC?td`e@IUX7d({r=grt(mta$EhBEP*(`f?Mcjd=+vjp;V9YZv7`z&0q|8tV-XpFo*@<A<G>8^0;eSsl9X8_w5!6f_L4Z8_*MiI>@%o(V!;m{dc^oQ_S#Bc+sgN2qw>x@pEe9XA3?qX(WV<x8{(gznqe5y|v+PwZzZuydDSsOX}iE)uLG?CL)fYO+fnK7o+@U+*G-QEu&K2^(ppz5nOlxCOsGX-Iye>0aN0fl7$u|cOOBIwuT^RQ9U{U%OXAj4+}Ri)lg9)w~=`<V@D*+)qc?DAvYuzp&yMJZ}meJ?rSPYCh@kv7Bj%#0p1DVjl$^X11vElJKayJKE^LnB!N?GkC1K%2jbuCs%K^?!r6YvKz<g<S!n>u*ZL0->0X<H1+rH1@Xv4j<s~0nVIkS0fMzQl)3=wa8HKlxkbQGCR|@ZPv;VpXpi7KA5k$>0{-Zn_ebwS2A$iXp)&(YIb$=k3)FvL_#|$HDfHPv?LuiZczB>-&JG?($Z+H@+LUWsP;6K4MxyGy?AZRw0#Lfd<t*s__IZlJ%S^GGl1xbID$TQeEVK9dx*Zf_MPN#-ZXWk=;h-rKp6<#L#4iayKF<%uAvL_!Xr6wMOzMP1c3+4sw+c$cB{Ic(jM!<9KjO7s$q8t>^6b@$J(zoKX9f9<_MMuRt>?W1#DV?(lV?RKBtDm1vYG8Bhs5rZ(6<i5^)oc#&TNk5_rJBRI;Xt2|N(!Wv7>|UXJvN(<@f5M0(ZfRjXGcJ@*An`vuJQDwvcC1M^?NjJ|*weE~E20;c-{ru_nDj}q9U1okL_JxXAY64;{zy3b<T&tkgDK5b>6u3k@5uj#zL5_#l`Bqx%*h%2lEdjNG|9hf6nB3L!dE`ix5Fh>c@Q37+6z#JtoM+wYP0*gyvu?ehBq<WDc4>ig|jq*^VJk%%;HOfPC32Zij*8`~#dW^-E`3TNb)zDF~BgU(hT`q?(T+jBVLYMVO5Z;OK2Zx1k(eA3ZAOGtOvNHO;#AgzN*^CZd0$3tg9W3a_TW@V?#_1`zO}md0pV2TeG&v8Uu;_nKjw2TwF39>$EGy=s!Ji!Nn|CO976LY8C)Y+&S<7?!j`~^EBAK0{y%WuhE$)rrN#>OVya9A?nw@d6geN<M3R|0<Isb*zYwrpA_9e<fC!Uf#gNK&mL1}8Z<tW&Fa}9^?g3HMT$IiNwZ~$KDP^!;z_F1<3Cq$(08zy?Igw^OAre^qTs`NILOX(LrmphlWB5Tco?`|4aQ>G9K-Aqigok7TKXAm=9c($(g!n5I8{r`04rghE3(75J78FG_ei&EdPMv_gX9UGDYO?}Q-EYBbN_aK+sUF<uo=@+x1dNDJb3lkOM#H??)nJFuwb8c`)Kn$PqW4aKm;A)MN76f||5ux3})$F7ueO@emUM#tMlx{PNdl0Kp>574qGFL$=B!q5IQp|<FYMD{RWd|pfoKy;=s&V@$Sr$@_@Bg~%rvz_sO8L;I-hxP)i=;)7v@ntuMADCX5r|W?SktTp3~t+c(U1s&T!703M7e-47ZBuP1d$9E$%rBuVI(7n#8=1as$-3+V-2cfa}})x6|H3_mA%wZSEex7r`FG|C^38r<M;J*g3(+9m#!>!HQQntR|w=~qm0h|vAg?WvGtV8{TGUhC@z#&m9mUB71r#;JhK;@ITGVLQD2WvciVd1?sbLdj9W|a9JD&ay^(EU5#qULx!$^5W@z7Ll1LG~her(dU4bB&@quQb2+;UIGtdZj8;x;{W}wPiuUTuCo0&bkSgZyatWjoakeM1~rUsco2Kv(_=rdD;%(NhlElOhx(%7OjwjhlyN=|dh!ED&%Aalu4P$;|PC@2MOaumFRDM(I=l9Phuq$oKlNKT59lY->rAUQcoP7acjqvYfuIXOy>`w-ekx1h)?cbF|h(s$&5ks0U_!>1fxUMPo`7lH{9pF@U-7XzrPUkYCP@MH7v-7FEQ`CZS%1aDHR(yr=Ib;x4VeH)mj_^dK72X+(HdS<KMTq2uGWDAqiqKI1%aSJ2vJL2<}B|2%zoDXq9>4Qx{G}1_*mQ6HdM|up`lWjp@YM3HeBG{g5Kn_j23uNX~B;idF9_OckUl(?uv_*eVr%1rlEnaBCOhGbJl*|;RC`BnsFGbspt)?PLIfy++vFE6ea`4(VOc5**Y&Ld$3g?up=#yEZWJ(ADd})6$Lw+zQ<8pK9V2WUlV6%x2szQCmDc)NR-)0YG`%QqSHUtPmfKYaXvg2Q5r=d|>(4)4XM{PlmKKl)asw%j(L1Waj?y=B}&@!hL9)tOp5kthnQmlHhN};K~>p<0a;e{BwX(uvi@|mU3ddj7Y3$qIj-4Tke5Pz9QTp)O)PmnvZ4bM94^{+Eq6zrxKt@dhG`A614F2@kUXIFXH5L6x*(xR3M5usdXBN=hth=E?jlL#I$7b9}WC(^4+cT|wyuD6i9oPvFN+9C)%aGaqDspRyM)x%qp6Ih|m_5l+%f7UMnXrL??CJEI>X+QNyASKpeo6tOzI<K6aN<<NCryP3$kl8M?F6A0b^_mY<ubCmw?X}=wrx)if9|#f-at*37j1oI{xAY`y^Rcd%$rXEY!<7~?d`_9Y4U=3kZRpIXd~7513AX&dWy{)ZVA;B>ioRkE*NFxvxf(dWgYUGW6!m(FQ)U-t)ruaNWP5vHRuJuIY<BYJla59>F6rnR%cT-SY}@D4smB|d1Z~(=e&{xEHb6R(9oL4I-;*f~);iuLYHm1Vh))AcB>65#JLz1G0ec`xH!B1XpF_jpB{RB}l3f9jRpZ4>iG|ivE+}0n?MDv;=^$9sY9w<gnFGlZN){>EZKosA$sdknI*)`zaO*e!PtlcRj_Ni*iaAM}olQ;B(Xo~bHHV?*s5m#Zp_U-j5{6pBP)m>l0DaXXlQo|e3yy@eTO(%pl*5M$)ui^)A==vY^SMe2;S00=IE**x>u6uR1i5v*Y-sPX3c({McSnj0iTaQiFh1C1^*>M+&S5gm%w`h(<Yn^EQzx?&=^Yj&&{LJN!(EKLw^i|)1lrSWLhCxzZlu<VwHWuYV&~5P=JvoLGIp4105)WI#Z|GAoZzY+*}}DiDX$mdz;+r>h5>y?nym-P0x`}opo_bjWP`^@?VS<22Pfxa_>>j;LTN9*erCI8r`V08TkqoxIoM|iaG{ZeyOx#%cFc(hp0zY7c$gO4YiUYwGa)$aqVoFwCa&{W;bM{Dd-EV5uy3!^UtX9Zn63J&BM0K(*Ts&fOG*B9q7+3SnSyj8jMROSXiV*rM1#d74MON=5Ib2Zq$1xrT5bfAxP_<2Sj6x-EJO<+3D@AtZk!NWvpMOQK*M7}Jn({V>7<#7zT^m5u~!!@M;89B>9t3mvT?Mj864DThf0gJK($4x=GZkt2*QIPJn-ScAK|U1a3Z>X0z2}T*6|nS2-XPp2#x?w9ntunvBG)x1WEp$6gX@oEtu`i1Pr})wzm~9G`AHnG`AHTsBSCZg7EPWvq4rmKV2<cQ}$v~)X5uOcM!TwQ4b;~Hoyz^=HkH=O$S@Ek|T(R*qBam?#r?zM2FrwKQnl{%%;}H?aAZEL@<2nMB;SZ3HFfTQx_0={dQ$OM^NSnU63OvbB4S<d>Sf-_C=ukKKCLJ+82TAR+$gEpB9!_tL%qr&9@G$*0U8t%()mD4?N+4?q|e=Q?Wf^+)UmB#ca*ei)CiLdGIL`9{y?A8{cjwAwEk4o%*tkDxhI`3Ga{XL~a*G9G3P?$Lz}O-l7dK10X`ZD$9V;&{3xvpE1%7D-@J+9O&EkTQGaM;!%sDXm%K<*wyWkZVz<3)kP;D=bnSz@iR-Msg-L*&tQZh<WC;CCy3AK;N;Vh3a(p*)d8^eH6?TP!e-}t9$CQiJxh4MT@8CvU%rAe^7}z6^=aAz1*Q7^^ria!^d($th_l-;FMMIvpgbxivuSOHU497!=ebo|O3qOoTpn+~s$mZz?`UxgpB3aV#3y$kSV`<8P1;8gkEmQy@K!DbPvw&ER;~wU5YMCwF0^0|YGJ3!(X$oAr)rZBt^tD@&XbG}l6|v$R*=JxWw~Lsl6bpH(Xa*av?!hy1=*q?gKE&}<#w=w_$G#h%ZXQ2rGdA<uWQM;6WS)q1G@8tKnzb)NY^_I*Ye7=5TD(u;}asuA$<IhqKh0-$ncpp%z<DDSPd8iY*=%3#Xz6|%JSvH5kPf*WyyR#7Qs#|IMQ}v*^5CS23{=4+8B|THSAyM4-!0mf@ccEtg-(XJbV-VFp|CYd@ChMb>4K{D@t3F*VN8h%!Yjb>RCLxFgxwJoh_g7+@#yr*p2jAM;v(9Cmv^0XAg+tQ#vhTxMG(+Bj_hSrQzTjX?=D_hM3vbAZ9mT2;x(2R$M5X#`P0VNOW3K*>@%&?B-OGL}#;)7$0F$5bRKom>KFVHrybSp-=a4BhQJ~=iyThbq*XUg2GwigFS*Hf>A^>1(NF2`h_)8ZyL@Y|Ld)?D0u73hT{t)2|mg31*J4n5RrgFoySi(kW}9v{q!Y|hp?x*=<q`6Wt3k;AUWKKkYOlk27d(Y=#AcEkoTyNXL7?ghAwu7YWTLH9=;K@!#AohL6`(*_LBO*A5|@%BLPK@S|r&bNv@w$OFk$hspzKMDxEkzUL#1QE!b6VbU(J*q?irQ8j9_G2G5%!gXKO3<WBs7(#y?dRmF+Ht*2a|zff*7TqwK<9ky-FhlavGA*u0y?#AQ#RZULNC@8DkUvfm?vm%#l5%m6Ik4_N8U)@oBO6Noe))c`K!4^S?powVB<asqtCTaT5jG+CZ7>@F8&AY5RLHCtm{_I4Bpq;2NwDB-glNW+^@<K&s{F@Qm883SYiJ0+u#=6Gm*<?pK+PxXWoyIfRSFmZpTCKMAgGR5_C$jlgh@p+9`Ic$CgF_-ja1#=SE<|vX6oPh=Lbc47_zW^LgA$)niO;CSXH?=rm1Jg1d<G@HYK}`}``i*QLl-y0maL>*_nmlByJk~O7xQtGf$g+%LDYP)WU-Q~y9J|OgQ%;o7Oe(R*C^^5MO~w)yS>emp}CH8Lw$MXhCcRgZ`5RHZq(dR->8XjL`fP^l17xI5hZCvNg7d-hELMOm67%24kaDf&1r<?zPuK@J%<n?I0D$d2&NcvbRIS%nIrWasYi)NM^s+2Mv^s<T;mFmX9+9$7+g2X%lX-c%k5QmuzhnlsAqBv`HE8uwbdHKWs=yPBtAuJ^k93ltOvzTEyFcdk`CZmrf&C&d(8Ks36mk{bi#}1<0<0$y=I5BN+8QqupP}n`=jw}518On*xfuR>~0<ubG`?k5yxXwvA!eTTiY9Hf72GigB<KJG<poI_Jdb@?5J<a2qc7VnxEM8n$u~{R{|$>>*5u4LU)nXY=OKsM4)|VQpJC*we`}(ZOIR|+e;z?yIIB%pTp4c<Nw_ymkXP?bnn5WC1(K9PT|C~tKflFGDT_HbVjs&h8A@P3l{|!%d3d%PR`HVFsvCoWNsKXPzahEh7A;g=89kgg`l|&*uW#$r@rEhQCb)Oy@PODY^_)e4-*fH)rAL(DzFWQg6LcHI#*8*KIiHJKIiHe7HdYpkfXa_?_tukfT1xhK!~OV6|#<p?EspC%m0u`k=rHTQ16m6G&|x4s?BePK0|Ipd_%n<zD!xxRtyh9w(U8iWwtEs;5F2ez^gy!m6LZ|eX4>XUMHn0$AQ8|@WCvq)@G1wf)IA~c}jZQu>&C#1tr=CML$(S8A>-R__GA1B;d<D)h<wd+J#MrNw;p%j_+-=Xs^P;b$f%k258Ns$QMTz{oF?4Qej3o>yoeHLiwH2&#inK2*p64I|-C>cfuzi$8~rAFRV#RR(aqC!Mz>%tjTLw0(KKPT)7a^<$~RfE0+yTxy&HiX`{s>TuGjV#zqwF7{!Vm-VtyPb)7irXuQ6oU_*WN0K?Vu%we?6%>xgL6JhI6FPJOC7227YbVR2VG1ei5PuYlNyjpR0Zdstyk4bjAEXDSr?DHiNJYAL)JiXIn=x-c8i*}liReMD*r|2jDEk-ihe*Co@K4k%3*hLaAlwH<=12pXFNEVZvbFyrChn1(|IryE%_C3TAc_thD1Nkn!Tr?D0IuA}0<T44B^IO)l$r)L6i9+smi4yJtJHxyKr9~qC6!%4Zj=iY4u;n>WE_^2lzQ~x3p(6%g5M#QUvyiVj3;LR~p{_X_>YBsQ)EtI#Yl?r`M4~zB_E5OL143&`Mn~f%TW#%^{$Qt(BglRa&ocOB$wq=t*<l`-KT%|d$=?3Lw^jRC@r-P9Eo(N}2)h(q>Cg@xHG_vvaVfbAuV4<s%Ramug_ncyN)TT0;gu-75{CCK@9Ph~d-@J6LCF+fGI%sX-v-F=R1l?XZUf|3bn2Io6!6B=gXDCZoQAH+)ItKGXKa%Myv8;HqOr|)FZg^+?0i31l=hM_>l%u|L%iUj<S0O%PiF9N+uid|{ulZH+wCNI^%2JSO!kJ`b{W6fx@Ax`+6b4cPBwSh0}p~_&yQmWA|5QUVI}cdZAAEN&$YpWfjWFCg3mIT1JhmSBUc2R2zU{_H_7oBxAX@pxAgo|7d?<~SyOllf{?U%I!wJJbZ)7x6HrJ9X}hH@)zodymF|Rfp$!+>2tu1)aXQ8670c%o%V!m-eXxqjD<-Fy0>$hVvs280V)u&ODfU1SoRlx;G6EqN6dKmop8sO-5I%>NgFqL&E=0N`&>dcPm|Iks;d6SpCk+-F$r;2veazFR8pF4`lEFiPZVGgh*Uf=g_F^p%YhDZjF^I&11j8%R2WJrA^a0Y{L~3$M(8q!|j(qRthE2`|uTLz+kmaurX#ANY$xM<uJ?JXKOVR~b@-iR%*<D1-EA(gY#V`<rq`B?Fz$cm1-Q7%rSW*;AvbS$A45Cgx>I&^#aB@}!B!f@N>3c&MuBWu=(om@PNF5?Lg9ObWK{HnN30hN77vf_t#PJ0ojxP?;XK|z;niNEnqG(bSO^Tw)C&;s5Mr>J}f@MK8=r^xIvyxnN9*!@9Ny8FF6us{eyl*u5G;4{((&Uq@`=As<bEP;#T$Jen+?Nnn4OPJ%sLBKPvCTw4F(HP}Y~}D-WRoEwSjeNo8)goo&OYiK#Zm&@;&m@tC&3S^fok=tm7-NURf?XK?Dew+AvPak55#&ThSvXCOdkp2b41W4u}4XqZ_T1Vc3#R^?Y^)p2%k?md@kki{rFuQIbU-isCD3L9RxK5d<}u1GJvlPP$OjPWy3k4bj8Hvo;jG0;ZxW{KB%^5FC8JBhPEI7@0CBP?w5bw9<g_7?2BL)@E#@mA}A!^`LZv9O7a{f`ywbL->I=Lf>JWf`aNG3Lan|J7Tr>sL73=z@!J=<-tz3}y`;Soa3ED)rH;=M!5YD?lGM+{=~l0vU&>!iz!OzQu7q;c$<<J<Il1<dC**K`Ccoj0@*fBu*_%sBYBN#LUA(8JVbjGojpf8cr)49uXXIzMir8LRxSuPd{`PMOO?FHu(L0_mlJSn>3&@5X_xQ(#t*MRq3zJh{&?XU2_e&>9k2b6R&ipG_yG}gr#q6TEZ)FX1T#*s$S}c1+*RtogqDSfFxJ9aaNy(a!GsLGj*z=$)-2?f;ik3V)JHEX*cj}r6vFqzx%B|-<HMZ*~{dOS=1`lx%IEX#0KGiNDKHEEv$3K;?c}6F|bPC6La@Xvt28A$ZB<2c%Z|l*zlEFh(mwe`|)8x|YlY#7bk73=8Zq5?#fyx$;z427|1HmCPh`9O*xrRr((JB9-<OJJdtx~VsW#0jVJi5K@^0mA%l-uS*n%KIL=zI;5Nlo-Ltr}z&OyJ`v`?RiP$A8WKybjEtP0g|B*2+1%ByMO0OTc=-z_U_){>Hb>bNhxXb!-N*{dsaas`9$089cOl7qz#m;S~fI#Y!3{=)LlFPxYrA`yg69@p_6)&dcQV>cXyJ{qeuv%J+pWf?dOQ)$dlUrrQklLY>YYs`p5}dv#pXSx@QS?$N9gifb@~uN{)2Xla(S+(0rA9z6OldS*pzv|m_lkPq%4(Vg(VDJ^?+>M5bjp5YYJE@m07r|R%8lzrbo&wu*bHqB0A(5lI#j}4th*1?q^HE8JMQnR5+O$}00eQK~j%gQ!(!S0jTeH?3_L|eiV!KZ4VHe_E==j%UEn5JF!T+=?L8<azbrbT<J<M8#`uS7z~c6^iyr&*k4J!{5i@JsA^S=iGV1KWd~710!J$gUSg2(@}?kz^C|CIgN7cq6@mj-EXmQPM}0^x;$4(a&}hE8|4C8`en8J|qGW(r`j%=*wb-k2{J8x{sjy;Cc`ocujCggFtb5#p%V;=fu)y!zV|4Rx!EsryL=cRj_!u63O`zPe5`*)-Sv&#JuC=GoPl*)%3wfB{YK<iq46fB{s_J3KG?Z6LL|an2Qqctq0X2AX2{Y7-fC1fW<~Py6E%OBO4q#i?zW)@|rn9UbA?y5{j)0;7vlBS8YypuvJt2i@`(Zvh%az%h1^GYbdm>{l11m5bYj6u~L0uvf2lp4GRUGdXChyiQJwE(C`Y*pv<N(vl*4yjLK{VWj3QSn?ae)TV|ppW>k<fD##fX<ctb(Mg=*8f}Bx7PG6At+44QNuYeu{$y|Zw&lNZ}AFjaj7ZiB@e1YdLDDeFG0;hrXcKn_-G-WH`D_a3o4t?3?&zEifg0jtDP_`*3+Z2>-3d%P5vQ1IhKBxi=3Ooe`o}vOzL4l_qe~GHVQ}h<nt@aLP8;>vB6qRiX$`)I1Hg!6)AY#6N=vXIAD|r&>pb4`C@22>7Q=$?tL5Y{B#7j`(B`UHK6j_OitOP|?gRE4al^SKG23e_5R%(!y8hw~G`UY#1=^A9ZMwzZbrhAa-?law^O!pwuJ<4<sGToz0_bAgn%5)Dh-J?u*pJ_B-(<iP6ZK(enyN%=8YdgCW-$TlKC8J)taG$T(nTitHH{~fYW>O5FUCx0I6ql(y7-;vZV_D}GvVKiH83&n~!9&*(`;*IoZuYv=hM0QPOQ2i4ZVkk0BxaMhOnT0#&<MdJ)}lzkV?0FA8V@PxB;^t|$?(6P{qXwPqu9H%XCfHH-ks^v`iXY7`~IPJ;fx}hQAG2m^Fd(qED$?!3#K4UNI{r5t?-gLmh?Ho^(L=gBlQ+Zw%~0-3(6Cs*8$P%pu<BSD2V$LYPLgUtvwD0-v#jkz6;_dym!GT8B0~C_%1XNK@^dM5Wv0ULNG{@gb+Zb?h`K|1W>96*_03h_|&I+7gO1v69`@oN>w$8T0g&avWRLx?hoO!E0%1WEtxoR^T@?XQugIFdZX=A5rB&TYy=QRFr41_ORUxiHrZz{Gnk}}?}@Mzi(`6E2(mg&z-(4kdq}lp{=lT*yMh^Hv|aj$dQhB()NE*0BW2+@;j$hmgJ<ot=|-3$m?Ky;EI<C&+a00gdB}c<<W|^Z2f$NKGl*?D#a5FhJtjWb9E7BdAPM5rK)Md3i8Wu%ZWjB#z~X9lG%y9d2+v})v+C$%pTK8Obm5FdL6^{m5W%70u@*T?@`SWa1EG6i$@n6e1w0p)D9H<jq}@%va9H&RkNQ2=dde468^Je<sBKC{eBsC)ooKk<GsE@d3u2_?fljhSutw@Nl5CM=izIs_*_C8UF6RrGn^!d4Lk5J|E0+ib;Z-kJW4R#S=9OEd+#==fm3ySz1Lf>vMzqg`KjrKr$q=E{q=SyP(O%-4Mlq^Yxp-k{yxA}uV{`}cDNg)8`0NfY>tCe4ckx2XO~iv;!+tXKaxU1(<chX!hbj9b=kOgwBM*7=8xwW&8>0b5c&25hFKJ_jPmqPPp>*Z(V75UbERp1t#Za-W)Yryw6zb+Tg--6!Y}X29BZT&1+@@{2G=Z{`N$(a4Ml*j#4}4Hyg95KN^;NKvzyp!mW=}7<kkq&lU2U#nlJ3nB6_3biy>K+k?0NtE1iaoq6+E6k1$>@9FC1w1%%jI$wh3?f+UYr&CFTXuBugz*Zl;$hH`L3N49zm-gF4Lmk;nY1ibz6u44=sgUU&uXp^VdjN%qRTx`P^g#zLRyU=|9R6CDisV1|mj*kc|S%3~h*vj&mZDDoObUZZ$w6i*A{X;C~ail;@HY*FMbio6Gr_bBonMc$)$dK8cG>2r|qpu%W9o3OEY@EO!SmIGD-Rs#kB8v&c1^)FyS`g+z?{J|^OtZyRCPQjoTMJHCg7&(?<Cx&de#JLLK3}6ou(`{mw0XO>lhr6)LWVujym#8x`?J6s-r<jR6D6Fj?EOJDl=r&P*u!W*667A2d{J|OO&p>~sNR+4(twFA4S4CHT{GT^|xv;*Oi-k?YCO&`q8HCwx;hn+#g*}pl2o4Q<SoS?Cdk94#64h=bCCP$B!Hp=m8I=aX8N#HCh@mdG8CIGZRT}iJ@1oyus@KMFX7z$s#QS68IrT<fxx5N@tBis<f;XDJqd8yxnv@yKFooce;}YNuVHA|A%hPmeMsiJgzM0;g+05`c?kXPt;{QBWYS%YrD+HEgLCziFQg1Uj$v}4RE0s~MMO(2xyJ0?F#wENrn+kP&f|Y#Nof^scjx}7^KT%jHV)J)bTyDdQ%xR)$Yzp%($0IBO#Cg|-Icqi*3ze&b1ucyCh0OaE5Xx$s^Rj8#TCmNQrDcI?;0TmQpgetAW}rHqDjH#?a~0Hh>^Rwya)<Gm4QA+-Q|uHxm~4m$tA;a(X8u_GZp9c_4qP$dGpoqSq88w@@ZG~E;Jb(I!tPU4dJs9z5;i<FRKYzqTC7Hb)d}LXPFf@~Ik!BY#DFn}6=d(BGx2&YWXtUt7&rsL83?8wZ@%#+AMd~ubZXXHCRK%*WwUS~yQVm=UBT8pJPTGAR?+@k*i=NN{P<tjnf8So(StRTtdV4kBwHlONlGf40=^vKO&dN;g1lm$cLkVK>vot|5--r$l4ohO;MGya3p&Fa(F-#Nu`@I|s-iq!L=TGCMS<*<p-LO`$8Z1c@eOPbUT6MN@<Ay%)RMV{Qu28CSCSVB$?NuCN<OG1dljP{hUbC+rGDX6#|z3;Q?3|1g!|CffThtHCvyi(Lx;7xYbDaz^WSNYh^@YdC(GYs_<SeY9}~wjE*x_C=)xivfE0Xjk7iRidO+|gTr~1e7TcSVjM~1vwt;5CcQamS(db%>F22Kx$1v4`E0MCdVg*`;-Lj+*ne|rIyccW<!FQLIfcTWl)))3ja(c;q%*U`~5`?S-4CEJi;BZl|)5M>PdbwMYGhs@JUd5FN4oRn6h16qOY-q7^*T5fZZq1qC$*_RnQwJ_}a9;71Lg!P*k#-FCn1~=gg{#5`yR7+xQaIQq7Owh?BAQW{(}#)9IrbUV`G~$`n;H8=)^d$}XS@lSf+`M#UB34N#l78)J$u-AfG_w?Z_s_2j(bBL4SZ2F>Bs-NGlR>FAif56d~&A22f`P@62TTh6H$pWRD#0X(5Saay+!IRP#?*^@)4B>p5J$ZQGQ00%26X2Ca6ac9Bdy?3B(=@A$8>eBfRoJ`0?Fxg?Ft(xa$xx+u|}bE!>4-$L%m$88&k4vve0EL(@F2uo8tR4)*fT=Tib6d_E-ve6Ah@<dEO`_l4O@)@~x|r^ru(qnHreuR)0&cEw)tytjbP>~wpt7zhNzh^64IqC>=er|d0RyhBm?OJKChHLKSrSpEd-`!%1T6VZ3Sj}XP@v{B<#K3@crS3j5j7}#WuVwTct(nv!4VbBa7GRILF-lBMLQY6pRjDPWeBulnv5w(5G(r(2Yo&uN0d70o-eQ5{EvCaAkPIu@7v<h9JdB|CgldO2O6>;ynZ2vyzgQX33_?p<xCgwg(QnsIFW&bq#)1)nO`xP?ez4+8~0MAE!;0V+~Ts6;%K0grT2YwucXn!_@sv(XWy1Z&s!_x;fG#|yMTyefIYnXogFBztQBFr2~=18*ooTH8Ka&o2L#e!>?^%V<Gd7LGN3-!BT2rA6JR=ahzMKWQ^K^d{-WuU7!L9n)|8cKv2dp4_%Pu1KVSgkrfdjv-m=G3sb+>|JmYCkZ6u4Z##b+6W)8uln4{SI*2o#t?w(+k<p9>`6tDRgi*S~4?tnjXk*z0#?az>C-NqSFoarKSwqaYZ84%}u8drZ<n(Y-pCF5K9DW1X~2VY@H6I>kztP{gbsC(`OeU2(r9rUpDMX!yKuX2-XO;2=*8TN$OFOAX0}&9Rl^9eC6sXs9XeX<?1P@Ts;MqtEZrH^%PXD4OQimY-pCF5K9DW1X~1k<=RkHE@q~3^>_2KC`^87pyL5|M>EoOEyvkrzUo|y6~s<rs8RnTXV6Hbr79a`WcUoBG{m}4Y)4%Nvi=-60!TZK$8FA~*+kTT{I55V+)Qp*QnWkEr}@N49hwf2Z;7fAzPyn%%Qqb&$(yQTpz-09S8MQ3d<qkeh8te^R0HDa?gP;b9y0fL7$^kssWa#<3DFE53L+^%BqfTZ29Z=BNsS_@Hj<9sjxxx_G(zjla<XjgmZ&{*g7}mRPzSQr)*gs<^rrMAyM|4x_aFc3Z9H_`q2!R?!t9FT`|-by0sdu0IF96>Hj59zBWb&_l2V6VF<)E{385gl51##;1B))f4Xcd>pG}8ZeQK&r&AhJ8vP9cITbhp@PiImNpR(n;u)SvQGC6yruuk98&byfK{I2n*-En8tB#@9vATpc4!&CxCvepw4!6U|2La`<S%RM!@pG**+V72i%0?8~LO+6~N*DstJDz||Ln9PC89K4KN#c4yDKBQ?w%Gr?`5KjIx1ES2?&>uRQctMfe(;;%gYNxbtb<D9GuoAH9VyJ;s3s?^r1Z)IsdRBv+;WE}I?%-mC&!TGdhH}yAz?O8?qI-=@knh%qTM9Kt(c~zaZf}A>IHS1n6y&G&^+|@)Dl5l^Q^OiWL>F2MFO-aY(l=B|pR^aKK2m|;k#$ylTB*ZMLx2pQQ#Qa7-bNjNx@f11cK%rZb(71qW8g6vadSDd)@ej(SqoTqY_=RQ@T|KyQs>ol4UMe;!DRr=21L8d<{;tQP8X(vybQc;1uo2yq)+-XXpvJKih}?3mXzS5^P)CM_`$f?H`KA$?B4@@9OgYRYXR$y+4sN<JnJqF{~qX$SC_vWl|+s*%`j=nN>JL{9>`9&U-3LBB-@YwrNU&`1K8UC`#P^I#z7d0ZYUq7h_aa3|276uRo={x&&iDn$ly2>p<$VlauvXZrbq>OukSYQ<fM-pqxBkfqN}2iT3;n-s|^;Qp#n5yv>~G%8tt$G9a-(b>f9^rtZtfss4+?b>IbABP*E4PRwJ|;k=2Ow6V%WDp|)5ATHAuA0|+Q2Q41z`2MfFdJSaq6ci$2~uiCI6SP_IaJAm{d7!ZsI>OS3On_h>Y*7NA<^XB!W;p|dtH2Sisy%vbCzY3Kn&g2mri||zrgI}ojSX|l=4XTSsNLMiZ);I5^Wm*HU+foioXP4T3Cs6E)MZJ1*60>@;@;_25m4K946FLc!qJ7Sx5~Q8IQa}RQ^jl?AumHh=ELI>`-J;SOOj^!GtZJMm{{@fYKTv&yuT6Gl3C|MR3p<kRKr(+oGJi-iAjzO5o3CH<^=qzv?YB&duF2(f#=1Awov{v#@h(bZEPu{e{;V<nON5O1fXt*I#zXKPg7XlNhj8zMfYE!1-a~XAlGjUKFF8H(dgS%U=@qY6yk4<-d`f%|a?W_Nlg?kVF)|a1gF{kIr%ss0FH^FTJPVO6<ZBT#ryHhE{bERX#<edj-e&r$E|N`Ur&$$9PYzFJ(%Ts*ltC<9&N~C8>tcR98JhHV1`0uw-p)WNIAf&ZxL~)wIgTHK0l|zQaOCby2SM+*VZ6RB;Qc}70y@bwf2AFCGyju8LEwjO;BHfuP^g1O&2_d7P_p`vYitS%LD#Mn6oRe^DJTS86H;&s&I3@?_~=AtVqh{}uKpniB_o1z0DM}rt_O0iSI#4qI$(Zux&i10Q0xtjcJu}#F!)$~2$U}a-RyPAdnKSrUbAk^mOqJdlk>$3_C~=%z7`Gp+jt@2-D9EP*-oM0**PKM-6Wyl+4^u{(aFUYDS1zxhsXGuWN$pMYM74pePA&Qy%qIT&TAuvnz+9(ish*nW~5FUW~82P*+qr&Ejxtwk;N{6O+q#a*(79Br<RkXJ^*4?QOqhTU_~*jC}t~VS=V=QHkHzpBTjxFd(hr%uvMwSRAqp!CUa`Phkl%5FyX6QxH~?YlRy-zkBsN_r`~A$JNDzOQIsrsR38D>ve(Q`Gds;T$MV`43fXHSE|sh7FO(ZqE|hCt4kSXbAXpJ>2qH&wL5PC^!H8f&Fl#v4Tkm4>YN4}WyaoZ!f^h}g8pPR4Sq_scoi7VYnRo|qY@dZ=GCq)lI~WS`HET$|K%AATtQY@VARf|kauu)!7^pOldu?{QvVu=A02TpDfMv({XeBeCzm8j4rzR>k-tC)ZV_vGsnG6MQU)pf3Biy6%3yuj!=O>jI<nGJ~X&=LMmO))8)@5DBCdVQ&4U2-j-gbT^+A<phF!>1a5l}WlHTekD1R^Bhi_n55LK5C!Fmz$#Z85ImH9zlXFm=*XNk@0?wNJxjL<yQDRI36-3oJnevS}WN^d{#Q2x^m?V)dc1v0d%Im~dQoe)6JWLXt@wWcg@AqV3<JRWq3YPQhogyZZ3For(hk8wbIJo{s~M^Ned0BZu>&@eqNB=sm<6RADSxV+j~b-dIA#<;I=%dYR9|R1`D!C)*a3K?};h1!dHNa`RpZ+zIk`f<Oc)Au;ckL<9^p4VOR&IN_lhcAvzYcDLZ!OL<;+C*-SqySq@N*t(1WtBP^vG?g<#v0Fj{Vr0cyG1&zL5h7<Ke$Q<Pc5?QtZ2rblu$IEsx=*;7wBKk&s};Rga$3o1C9jp8R<>H%YZa$etQIG(=}`;WbdL|k`hbsYHIbcJ@q-#^p6T!DB;Vg1Nx{?pW~O@}8Ifc{k_ky>BuTrJdvstDnknq>-maD9-bj@n?G*P%YCaSD?wb4Ea(txsAo}wcWO7$e'


def bench_directed():
    import json as _js, base64 as _b6
    return [tuple(x) for x in _js.loads(zlib.decompress(_b6.b85decode(_BENCH_DIR)).decode('utf-8'))]


_SYL = ['ka', 'to', 'mi', 'ra', 've', 'lo', 'du', 'sen', 'tar', 'bel', 'nor', 'qui']


def _nrm(s):
    return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()


def rt_right(c, golds):
    """strict match: equal after lower-casing and dropping punctuation"""
    c = _nrm(c)
    if len(c) < 2: return False
    for t in golds:
        t = _nrm(t)
        if c == t: return True
    return False


_RT_RULES = {('P131', 'P131'): 'P131', ('P131', 'P17'): 'P17', ('P276', 'P131'): 'P131', ('P276', 'P17'): 'P17', ('P159', 'P17'): 'P17'}   # sound containment chains


def rt_questions(G, templates, seen, nmax, seed):
    """gold questions from the benchmark: {group: [dict(d, A, p, r, golds[, B, p1, r1, p2, r2])]}"""
    nm = G['ent_name']; rs = np.random.RandomState(seed); DT = bench_directed()
    sf = lambda p: p in templates and templates[p].startswith('{h} ')
    rel = lambda p: templates[p][len('{h} '):].strip()
    gold = collections.defaultdict(set); byent = collections.defaultdict(list)
    for h, t, p in DT:
        if sf(p) and str(h) in nm and str(t) in nm: gold[(str(h), p)].add(nm[str(t)]); byent[str(h)].append((str(t), p))
    ids = sorted(set(byent) | {t for v in byent.values() for t, _ in v}, key=int)
    co_read = set(); dom = {}                                                   # pairs of entities that share a SENTENCE of a document read
    for d_s, docs in sorted(G['docs'].items()):
        d = int(d_s)
        for doc in docs:
            pres = [e for e in ids if len(nm[e]) >= 3 and nm[e] in doc]
            for e in pres: dom.setdefault(e, d)
            if d not in seen: continue
            for sent in re.split(r'(?<=[.!?])\s+', doc):
                inS = [e for e in pres if nm[e] in sent]
                for i, a in enumerate(inS):
                    for b in inS[i + 1:]: co_read.add(frozenset((a, b)))
    RK = {'STATED': 0, 'DOCUMENT-LEVEL': 1, 'UNREAD': 2}; best = {}               # a question's group: STATED if stated in any read document,
    for d_s, docs in sorted(G['docs'].items()):                                 #   else DOCUMENT-LEVEL if both names are in a read document,
        d = int(d_s)                                                            #   else UNREAD (only in documents of domains not yet visited)
        for doc in docs:
            sents = re.split(r'(?<=[.!?])\s+', doc)
            for h, lst in byent.items():
                H = nm[h]
                if len(H) < 3 or H not in doc: continue
                for t, p in lst:
                    T = nm[t]
                    if len(T) < 3 or T not in doc: continue
                    g = 'UNREAD' if d not in seen else ('STATED' if any(H in s and T in s for s in sents) else 'DOCUMENT-LEVEL')
                    k = (H, p)
                    if k not in best or RK[g] < RK[best[k][0]]:
                        best[k] = (g, dict(d=d, A=H, p=p, r=rel(p), golds=sorted(gold[(h, p)])))
    out = {}
    for g in ('STATED', 'DOCUMENT-LEVEL', 'UNREAD'):
        L = [q for k, (g2, q) in sorted(best.items()) if g2 == g]
        out[g] = [L[int(i)] for i in rs.permutation(len(L))[:nmax]]
    stated = {k for k, (g2, q) in best.items() if g2 == 'STATED'}
    prem = collections.defaultdict(list)                                        # TWO-STEP: both premises stated in a sentence read, the conclusion in none
    for h, t, p in DT:
        if sf(p) and str(h) in nm and str(t) in nm and frozenset((str(h), str(t))) in co_read: prem[str(h)].append((str(t), p))
    rel3 = collections.defaultdict(set)
    for h, t, p in DT:
        if sf(p): rel3[(str(h), str(t))].add(p)
    ts = {}
    for A, L1 in prem.items():
        for B, p1 in L1:
            for C, p2 in prem.get(B, ()):
                if C == A or frozenset((A, C)) in co_read: continue
                P3 = set(rel3.get((A, C), ()))
                dv = _RT_RULES.get((p1, p2))                                    # containment is transitive: the conclusion holds by the rule
                if dv and dv not in P3 and sf(dv): P3.add(dv)                   #   even where Re-DocRED does not list it (labelled 'derived')
                for p3 in sorted(P3):
                    k = (nm[A], p3)
                    if k in stated or k in ts: continue
                    ts[k] = dict(d=dom.get(A, 0), A=nm[A], p=p3, r=rel(p3), golds=sorted(gold[(A, p3)] | {nm[C]}), B=nm[B], p1=p1, r1=rel(p1), p2=p2, r2=rel(p2),
                                 derived=p3 not in rel3.get((A, C), ()))
    L = [ts[k] for k in sorted(ts)]; out['TWO-STEP'] = [L[int(i)] for i in rs.permutation(len(L))[:nmax]]
    out['_avail'] = {g: n for g, n in (('STATED', sum(1 for g2, _ in best.values() if g2 == 'STATED')), ('DOCUMENT-LEVEL', sum(1 for g2, _ in best.values() if g2 == 'DOCUMENT-LEVEL')), ('TWO-STEP', len(ts)))}
    st = out['STATED'] or out['DOCUMENT-LEVEL']
    taken = {_nrm(n) for n in nm.values()}; fr = []
    for i in range(nmax if st else 0):
        x = None
        for _ in range(200):                                                    # bounded (2-4 syllables of 12: about 22,000 names)
            y = ''.join(rs.choice(_SYL, rs.randint(2, 5))).capitalize()
            if _nrm(y) not in taken: taken.add(_nrm(y)); x = y; break
        if x is None: break
        q = st[i % len(st)]; fr.append(dict(d=q['d'], A=x, p=q['p'], r=q['r'], golds=[]))
    out['FRESH'] = fr
    return out


def _rt_written():
    """the premises store's written real-text inferences: [(A, C, wording, own label True / False / None)]"""
    try:
        from platypus.inference.premises import _PM
        W = _PM.get('rti') or {}
    except Exception: W = {}
    out = []
    for (A, C), w in W.items():
        if w.get('unpred') or w.get('faded') is not None: continue
        out.append((str(w.get('th') or A), str(w.get('tt') or C), str(w.get('tw') or ''), w.get('truth')))
    return out


def _lp_many(model, pairs, sl):
    """13 Dec kra123: the trunk's mean byte log-probability of each continuation c after its prompt p (teacher-forced)"""
    import torch.nn.functional as F
    from platypus.inference.closed_form import _ws_batch, _ws_run
    out = []
    for i in range(0, len(pairs), 128):
        ch = pairs[i:i + 128]; X, _ = _ws_batch(model, [bytes(p) + bytes(c) for p, c in ch])
        with torch.no_grad(): lsm = F.log_softmax(_ws_run(model, X, sl).float(), -1)
        for j, (p, c) in enumerate(ch):
            n0 = len(p); n1 = min(len(p) + len(c), X.shape[1])
            out.append(float(lsm[j, n0 - 1:n1 - 1].gather(1, X[j, n0:n1][:, None]).mean()) if n1 > n0 else -99.0)
    return out


def rt_eval_readout(model, cfg, S_, S_slot, vis):
    """called after the complete-then-verify readout has built this sleep's memory code (model._cvmem)"""
    from platypus.inference.probes import _bench
    from platypus.inference.distill import _BR_T
    from platypus.inference.latmem import _states, _enc, _sbytes, _open_cands_many
    from platypus.inference.realchain import _greedy_batch
    t0 = time.time(); mem = model.__dict__.get('_cvmem')
    if not mem or mem.get('vis') != vis: print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] no memory code this sleep: skipped", flush=True); return
    if not str(getattr(cfg, 'inf_bench', '') or ''): print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] no benchmark documents (inf_bench): skipped", flush=True); return
    E, WF = mem['E'], mem['WF']
    G = _bench(cfg); seen = set(int(k) for k in (model.__dict__.get('_t2s') or {}).keys())
    nmax = int(getattr(cfg, 'inf_rt_eval_n', 150) or 150); kmem = int(getattr(cfg, 'inf_rt_eval_k', 5) or 5); m = int(getattr(cfg, 'inf_cverify_open', 10) or 10)
    QS = rt_questions(G, _BR_T, seen, nmax, int(getattr(cfg, 'seed', 0)) * 31 + 7); AV = QS.pop('_avail', {})
    if not (QS['STATED'] or QS['DOCUMENT-LEVEL']): print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] no readable benchmark relations yet", flush=True); return
    last = max(seen) if seen else 0
    slot = lambda d: int(S_slot(d if d in seen else last)) if S_slot else 0
    real = [x for x in S_.get('it', []) if x.get('k') == 'real' and not x.get('gone') and 24 <= len(x['s']) <= 400]
    cap = int(getattr(cfg, 'inf_rt_eval_mem', 0) or 0)
    if cap and len(real) > cap: real = real[-cap:]
    MB = [_sbytes(x) for x in real]; MS = [int(S_slot(x['d'])) if S_slot else 0 for x in real]
    if not MB: print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] empty store: skipped", flush=True); return
    K = torch.cat([E(WF(_states(model, list(zip(MB[i:i + 4096], MS[i:i + 4096]))))) for i in range(0, len(MB), 4096)])
    t1 = time.time()
    BIG = b'\x00'.join(bytes(b) for b in MB); OFF = np.cumsum([0] + [len(b) + 1 for b in MB])   # kra122 NAME INDEX: stored sentences holding the subject's
    def occ(nb, lim):                                                          #   bytes (a byte-string search; no word rule), the newest first
        out, pos = [], len(BIG)
        while len(out) < lim:
            i = BIG.rfind(nb, 0, pos)
            if i < 0: break
            j = int(np.searchsorted(OFF, i, side='right')) - 1
            if not out or out[-1] != j: out.append(j)
            pos = int(OFF[j]) if OFF[j] > 0 else 0
            if pos <= 0: break
        return out
    NIX = int(getattr(cfg, 'inf_rt_eval_nameidx', 0) or 0); HOP = int(getattr(cfg, 'inf_rt_eval_hops', 0) or 0)
    L0 = int(getattr(cfg, 'seq_len', 256) or 256)
    def win(sb, key, pr, share=1):                                             # kra122: a stored sentence cut to fit the trunk's window with the question and
        n = max(32, (L0 - len(pr) - 40) // share); sb = bytes(sb)              #   40 bytes for the answer, CENTRED on the subject's (or bridge's) bytes (label-free;
        if len(sb) <= n: return sb                                             #   the tail cut lost the subject in long sentences and left 15 bytes for the answer)
        i = sb.find(bytes(key)) if key else -1
        if i < 0: return sb[-n:]
        a = max(0, min(len(sb) - n, i - n // 3)); return sb[a:a + n]
    try:
        from platypus.inference.bytenames import ByName as _BYN, _BY as _BYS
        BYN = _BYN() if (_BYS.get('on') and _BYS.get('C') is not None) else None
    except Exception: BYN = None
    dec = lambda x: x.decode('latin-1', 'replace') if isinstance(x, (bytes, bytearray)) else str(x)
    REC = collections.defaultdict(set)                                          # the reader's evidence record: objects per subject (any relation)
    for (a, r), ob in (S_.get('rel') or {}).items():
        for b in ob: REC[dec(a)].add(dec(b))
    WR = _rt_written(); WRI = collections.defaultdict(set)                       # the system's written real-text inferences, per subject
    for A, C, _, _ in WR: WRI[A].add(C)

    def system(rows):
        """the label-free answer path for questions (A, r, slot): candidates (own / memory / record / written), each verified"""
        TA = [''] * len(rows); by = collections.defaultdict(list)
        for i, r in enumerate(rows): by[r['sl']].append(i)
        for sl, ix in by.items():
            outs = [o for j in range(0, len(ix), 256) for o in _greedy_batch(model, [_enc(f"{rows[i]['A']} {rows[i]['r']} ") for i in ix[j:j + 256]], sl, 30)]
            for i, o in zip(ix, outs): TA[i] = o.strip().split(',')[0].rstrip('.').strip()
        CO = _open_cands_many(model, [(r['A'], r['r'], r['sl']) for r in rows], m, vis)
        Hq = _states(model, [(_enc(f"{r['A']} {r['r']} "), r['sl']) for r in rows])
        with torch.no_grad(): top = torch.cat([torch.topk(E(WF(Hq[i:i + 512])) @ K.t(), min(kmem, len(MB)), dim=1).indices for i in range(0, len(Hq), 512)]).tolist()
        jobs = collections.defaultdict(list)
        for qi, r in enumerate(rows):
            pr = _enc(f"It is on record that {r['A']} {r['r']} ")
            for j in top[qi]: jobs[r['sl']].append((qi, win(MB[j], _enc(r['A']), pr) + b' ' + pr))
        CM = [[] for _ in rows]
        for sl, L in jobs.items():
            outs = [o for i in range(0, len(L), 256) for o in _greedy_batch(model, [p for _, p in L[i:i + 256]], sl, 30)]
            for (qi, _), o in zip(L, outs):
                c = o.strip().rstrip('.').strip()
                if c and c not in CM[qi]: CM[qi].append(c)
        CN = [[] for _ in rows]; NI_ = [[] for _ in rows]
        if NIX:                                                                # kra122: candidates read from the sentences that hold the subject's bytes
            jobs2 = collections.defaultdict(list)
            for qi, r in enumerate(rows):
                NI_[qi] = occ(_enc(r['A']), NIX); pr = _enc(f"It is on record that {r['A']} {r['r']} ")
                for j in NI_[qi]: jobs2[r['sl']].append((qi, win(MB[j], _enc(r['A']), pr) + b' ' + pr))
            for sl, L in jobs2.items():
                outs = [o for i in range(0, len(L), 256) for o in _greedy_batch(model, [p for _, p in L[i:i + 256]], sl, 30)]
                for (qi, _), o in zip(L, outs):
                    c = o.strip().rstrip('.').strip()
                    if c and c not in CN[qi]: CN[qi].append(c)
        CH = [[] for _ in rows]; CHL = [dict() for _ in rows]
        HD = dict(byn=BYN is not None, rows=0, s1=0, bridges=0, s2=0, read=0, err='', ex=[], empty=0)   # kra122 two-hop diagnostic counts and examples
        if HOP and NIX and BYN is not None:                                    # kra122 RETRIEVAL-TIME RECURRENCE (REMERGE-like; no rule, no labels): the sentences
            jobs4 = collections.defaultdict(list)                              #   holding A -> the other names in them (B) -> sentences holding B -> the trunk
            for qi, r in enumerate(rows):                                      #   reads the answer with BOTH sentences in context
                Ab = _enc(r['A']); pr = _enc(f"It is on record that {r['A']} {r['r']} "); nb = 0
                HD['rows'] += bool(NI_[qi])
                for j1 in NI_[qi][:3]:
                    s1 = bytes(MB[j1]); HD['s1'] += 1
                    try: bs = [bytes(m.group(0)) for m in BYN.finditer(s1) if bytes(Ab) not in bytes(m.group(0)) and bytes(m.group(0)) not in bytes(Ab) and len(m.group(0)) >= 3][:3]
                    except Exception as e_: bs = []; HD['err'] = HD['err'] or f"{type(e_).__name__}: {e_}"
                    HD['bridges'] += len(bs)
                    for bb in bs:
                        k2 = 0
                        for j2 in occ(bb, HOP + 8):                            # look past the sentence it came from and others that hold A
                            if j2 == j1 or bytes(Ab) in bytes(MB[j2]): continue
                            jobs4[r['sl']].append((qi, win(s1, Ab, pr, 2) + b' ' + win(MB[j2], bb, pr, 2) + b' ' + pr)); nb += 1; k2 += 1; HD['s2'] += 1   # both fit (220 + question bytes overflowed 256)
                            if k2 >= HOP: break
                        if nb >= 3 * HOP: break
                    if nb >= 3 * HOP: break
            for sl, L in jobs4.items():
                res = [o for i in range(0, len(L), 128) for o in zip(*_greedy_batch(model, [p for _, p in L[i:i + 128]], sl, 30, lp=True))]
                for (qi, pp), (o, lpv) in zip(L, res):
                    c = o.strip().rstrip('.').strip(); cf = float(lpv); HD['read'] += 1; HD['empty'] += not c
                    if len(HD['ex']) < 3: HD['ex'].append((bytes(pp)[-90:].decode('latin-1', 'replace'), o, round(cf, 2)))
                    if c:
                        if c not in CH[qi]: CH[qi].append(c)
                        CHL[qi][c] = max(CHL[qi].get(c, -9.0), cf)
        CR = [sorted(REC.get(r['A'], ()))[:20] for r in rows]; CW = [sorted(WRI.get(r['A'], ()))[:20] for r in rows]
        St = []
        for qi, r in enumerate(rows):
            for c in dict.fromkeys(CO[qi] + CM[qi] + CN[qi] + CH[qi] + CR[qi] + CW[qi]):
                if c: St.append((qi, c, _enc(f"{r['A']} {r['r']} {c}."), r['sl']))
        SUP = collections.defaultdict(dict)
        if St:
            Hs = _states(model, [(b, s) for *_, b, s in St])
            with torch.no_grad(): sup = torch.cat([(E(WF(Hs[i:i + 512])) @ K.t()).max(1).values for i in range(0, len(Hs), 512)]).float().cpu().numpy()
            for (qi, c, *_), v in zip(St, sup): SUP[qi][c] = float(v)
        pick = [max(SUP[qi], key=SUP[qi].get) if SUP[qi] else None for qi in range(len(rows))]
        best = [SUP[qi][pick[qi]] if pick[qi] is not None else -9.0 for qi in range(len(rows))]
        return dict(HD=HD, TA=TA, CO=CO, CM=CM, CN=CN, CH=CH, CHL=CHL, CR=CR, CW=CW, SUP=SUP, pick=pick, best=best, top=top, NI=NI_)

    GR = ('STATED', 'DOCUMENT-LEVEL', 'TWO-STEP', 'UNREAD', 'FRESH')
    rows = [dict(q, grp=g, sl=slot(q['d'])) for g in GR for q in QS.get(g, [])]
    R = system(rows); pick, best, SUP = R['pick'], R['best'], R['SUP']
    fz = [best[qi] for qi, r in enumerate(rows) if r['grp'] == 'FRESH' and pick[qi] is not None]
    if len(fz) < 20: print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] {len(fz)} FRESH questions with candidates: no cut", flush=True); return
    cuts = [(f"FRESH {int(q * 100)}%", float(np.quantile(fz, q))) for q in (0.9, 0.95, 0.99)]; tau = cuts[1][1]
    mean = lambda xs: float(np.mean(xs)) if len(xs) else float('nan')
    def grp_line(g, tau_):
        ix = [qi for qi, r in enumerate(rows) if r['grp'] == g]
        if not ix: return f"{g}: none"
        ans = [pick[qi] is not None and best[qi] >= tau_ for qi in ix]
        ok = [a and rt_right(pick[qi], rows[qi]['golds']) for qi, a in zip(ix, ans)]
        wr = [a and not o for a, o in zip(ans, ok)]
        trr = [rt_right(R['TA'][qi], rows[qi]['golds']) for qi in ix]
        if g in ('UNREAD', 'FRESH'):
            return (f"{g} n {len(ix)}: trunk alone answers 1.00 (right {mean(trr):.2f}) | SYSTEM answers {mean(ans):.2f} (unfounded"
                    + (f"; right by chance {mean(ok):.2f}" if g == 'UNREAD' else '') + f"), NO ANSWER {1 - mean(ans):.2f}")
        cov = [any(rt_right(c, rows[qi]['golds']) for c in SUP[qi]) for qi in ix]
        src = {nm_: mean([any(rt_right(c, rows[qi]['golds']) for c in R[k_][qi]) for qi in ix]) for nm_, k_ in (('own', 'CO'), ('memory', 'CM'), ('name index', 'CN'), ('two hops', 'CH'), ('record', 'CR'), ('written', 'CW'))}
        return (f"{g} n {len(ix)} (of {AV.get(g, '?')}): trunk alone right {mean(trr):.2f} (wrong {1 - mean(trr):.2f}) | right answer among the candidates {mean(cov):.2f} "
                f"(own {src['own']:.2f}, memory {src['memory']:.2f}, name index {src['name index']:.2f}, two hops {src['two hops']:.2f}, record {src['record']:.2f}, written inferences {src['written']:.2f}) | SYSTEM: answered {mean(ans):.2f}, "
                f"RIGHT {mean(ok):.2f}, WRONG {mean(wr):.2f} (right given an answer {mean([o for o, a in zip(ok, ans) if a]) if any(ans) else float('nan'):.2f}), NO ANSWER {1 - mean(ans):.2f}")
    print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] kra121 (readout; Re-DocRED documents read, DIRECTED gold used only to score) questions in plain "
          f"wording through the whole system: candidates from the trunk, from the {kmem} stored sentences nearest the question (memory code over the "
          f"WHOLE store, {len(MB)} sentences), the reader's records and the system's written inferences; the best-supported answer given above the FRESH "
          f"95% cut ({tau:.3f}, label-free: invented subjects) || " + " || ".join(grp_line(g, tau) for g in GR) + f" || store keys {t1 - t0:.0f}s", flush=True)
    def cell(tau_):
        out = []
        for g in GR:
            ix = [qi for qi, r in enumerate(rows) if r['grp'] == g]
            if not ix: continue
            ans = [pick[qi] is not None and best[qi] >= tau_ for qi in ix]
            ok = [a and rt_right(pick[qi], rows[qi]['golds']) for qi, a in zip(ix, ans)]
            out.append(f"{g} answered {mean(ans):.2f}" + (f" right {mean(ok):.2f} wrong {mean([a and not o for a, o in zip(ans, ok)]):.2f}" if g not in ('UNREAD', 'FRESH') else ''))
        return ', '.join(out)
    print(f"  [REAL-TEXT SYSTEM EVALUATION, CUTS | visit {vis + 1}] " + " || ".join(f"{nm_} ({t_:.3f}): {cell(t_)}" for nm_, t_ in cuts), flush=True)
    ex = [(rows[qi]['A'], rows[qi]['r'], pick[qi], rows[qi]['golds'][:2]) for qi, r in enumerate(rows) if r['grp'] in ('STATED', 'TWO-STEP') and pick[qi] is not None and best[qi] >= tau][:4]
    if ex: print(f"  [REAL-TEXT SYSTEM EVALUATION, EXAMPLES | visit {vis + 1}] answered: " + " | ".join(f"'{a} {r} ' -> '{p}' (gold {g})" for a, r, p, g in ex), flush=True)
    try:                                                                       # kra122 RETRIEVAL vs READING (diagnostic; gold used only to score)
        parts = []
        for g in ('STATED', 'DOCUMENT-LEVEL'):
            ix = [qi for qi, r in enumerate(rows) if r['grp'] == g]
            if not ix: continue
            src = {}
            for qi in ix:
                gb = [_enc(x) for x in rows[qi]['golds'] if len(x) >= 2]
                src[qi] = [j for j in occ(_enc(rows[qi]['A']), 400) if any(x in bytes(MB[j]) for x in gb)]
            st_ = [qi for qi in ix if src[qi]]
            rc = mean([bool(set(R['top'][qi]) & set(src[qi])) for qi in st_]); rn = mean([bool(set(R['NI'][qi]) & set(src[qi])) for qi in st_]) if NIX else float('nan')
            rd = float('nan')
            if st_:
                jobs3 = collections.defaultdict(list)
                for qi in st_:
                    pq = _enc(f"It is on record that {rows[qi]['A']} {rows[qi]['r']} "); jobs3[rows[qi]['sl']].append((qi, win(MB[src[qi][0]], _enc(rows[qi]['A']), pq) + b' ' + pq))
                okr = []
                for sl, L in jobs3.items():
                    outs = [o for i in range(0, len(L), 256) for o in _greedy_batch(model, [p for _, p in L[i:i + 256]], sl, 30)]
                    okr += [rt_right(o.strip().rstrip('.').strip(), rows[qi]['golds']) for (qi, _), o in zip(L, outs)]
                rd = mean(okr)
            parts.append(f"{g} n {len(ix)}: a source sentence (subject and answer) IN THE STORE {len(st_) / len(ix):.2f} | of those, retrieved in the top {kmem} by the memory code "
                         f"{rc:.2f}" + (f", by the name index {rn:.2f}" if NIX else '') + f" | the trunk READS the answer when GIVEN that sentence {rd:.2f}")
        print(f"  [REAL-TEXT SYSTEM EVALUATION, RETRIEVAL vs READING | visit {vis + 1}] kra122 diagnostic: where the real-text answer is lost || " + " || ".join(parts), flush=True)
    except Exception as e_: print(f"  [REAL-TEXT SYSTEM EVALUATION, RETRIEVAL vs READING | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if int(getattr(cfg, 'inf_rt_eval_read', 0)):                               # kra123 CAN THE TRUNK READ IN ANOTHER FORM? (diagnostic; gold only scores)
        try:                                                                   #   kra122 GPU: given the source sentence it WRITES the answer 0.00
            from platypus.inference.rteval import _lp_many as LPM
            nrm_ = lambda x: _nrm(x.decode('latin-1', 'replace') if isinstance(x, (bytes, bytearray)) else x)
            ix = [qi for qi, r in enumerate(rows) if r['grp'] == 'STATED']; it = []
            for qi in ix:
                A = rows[qi]['A']; Ab = _enc(A)
                for j in occ(Ab, 400):
                    S = bytes(MB[j]); g = next((x for x in rows[qi]['golds'] if len(x) >= 2 and _enc(x) in S), None)
                    if g: it.append((qi, S, g)); break
            cp, cpj = [], collections.defaultdict(list)                       # COPY: the sentence, then the same sentence cut just before the answer
            for k, (qi, S, g) in enumerate(it):
                c0 = S.find(_enc(g)); pre = S[max(0, c0 - 60):c0]
                if len(pre) < 4: continue
                cpj[rows[qi]['sl']].append((k, win(S, _enc(rows[qi]['A']), pre + b'  ') + b' ' + pre))
            for sl, L in cpj.items():
                outs = [o for i in range(0, len(L), 256) for o in _greedy_batch(model, [p for _, p in L[i:i + 256]], sl, 30)]
                cp += [rt_right(o.strip().split(',')[0].rstrip('.').strip(), [it[k][2]]) or _nrm(o).startswith(_nrm(it[k][2])) for (k, _), o in zip(L, outs)]
            REC = dict(ctx=[], noctx=[], pmi=[], rand=[], near=[]); ceil = []; ncand = []; jobs = collections.defaultdict(list); meta = []
            for k, (qi, S, g) in enumerate(it):                               # RECOGNITION: every byte name in the sentence scored as the answer
                A = rows[qi]['A']; Ab = _enc(A); pq = _enc(f"It is on record that {A} {rows[qi]['r']} ")
                cs = []
                for m_ in (BYN.finditer(S) if BYN is not None else []):
                    t = bytes(m_.group(0)).strip(b' ,.;:()"\'')
                    if len(t) >= 3 and Ab not in t and t not in Ab and nrm_(t) not in [nrm_(x) for x, _ in cs]: cs.append((t, m_.start()))
                ok = [rt_right(t.decode('latin-1', 'replace'), [g]) for t, _ in cs]; ceil.append(any(ok))
                if len(cs) < 2 or not any(ok): continue
                ncand.append(len(cs)); ctx = win(S, Ab, pq) + b' ' + pq
                meta.append((k, cs, ok, S.find(Ab)))
                for t, _ in cs: jobs[rows[qi]['sl']] += [(len(meta) - 1, 0, ctx, t + b'.'), (len(meta) - 1, 1, pq, t + b'.')]
            SC = collections.defaultdict(lambda: [[], []])
            for sl, L in jobs.items():
                v = LPM(model, [(p, c) for *_, p, c in L], sl)
                for (mi, w, *_), x in zip(L, v): SC[mi][w].append(x)
            for mi, (k, cs, ok, ia) in enumerate(meta):
                a1, a0 = np.array(SC[mi][0]), np.array(SC[mi][1])
                REC['ctx'].append(ok[int(a1.argmax())]); REC['noctx'].append(ok[int(a0.argmax())]); REC['pmi'].append(ok[int((a1 - a0).argmax())])
                REC['rand'].append(float(np.mean(ok))); REC['near'].append(ok[int(np.argmin([abs(st - ia) for _, st in cs]))])
            print(f"  [REAL-TEXT SYSTEM EVALUATION, READING IN OTHER FORMS | visit {vis + 1}] kra123 diagnostic (STATED questions with the source sentence in the store, n {len(it)}; "
                  f"gold only scores) || COPY (the sentence, then the same sentence cut just before the answer: does the trunk continue it?) {mean(cp):.2f} (n {len(cp)}) || "
                  f"RECOGNITION (every byte name of the sentence scored as the answer by the trunk's log-probability; the answer is among them {mean(ceil):.2f}; "
                  f"n {len(meta)}, {mean(ncand):.1f} names each): WITH the sentence {mean(REC['ctx']):.2f} | WITHOUT it {mean(REC['noctx']):.2f} | with minus without (PMI) "
                  f"{mean(REC['pmi']):.2f} || baselines: random name {mean(REC['rand']):.2f}, the name nearest the subject {mean(REC['near']):.2f}", flush=True)
        except Exception as e_: print(f"  [REAL-TEXT SYSTEM EVALUATION, READING IN OTHER FORMS | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if HOP and NIX:                                                            # kra122: TWO HOPS IN CONTEXT answer on the trunk's own confidence (a conclusion is
        try:                                                                   #   stored nowhere, so memory support cannot vouch); cut = 95% of the FRESH questions'
            CHL = R['CHL']; bc = [max(CHL[qi].items(), key=lambda kv: kv[1]) if CHL[qi] else (None, -9.0) for qi in range(len(rows))]
            fz2 = [bc[qi][1] for qi, r in enumerate(rows) if r['grp'] == 'FRESH' and bc[qi][0] is not None]
            t2 = float(np.quantile(fz2, 0.95)) if len(fz2) >= 10 else None
            hp = []
            for g in GR:
                ix = [qi for qi, r in enumerate(rows) if r['grp'] == g]
                if not ix: continue
                cov = mean([any(rt_right(c, rows[qi]['golds']) for c in R['CH'][qi]) for qi in ix]); has = mean([bool(R['CH'][qi]) for qi in ix])
                if t2 is None: hp.append(f"{g}: chains found {has:.2f}, right answer among them {cov:.2f}"); continue
                an = [bc[qi][0] is not None and bc[qi][1] >= t2 for qi in ix]; ok = [a and rt_right(bc[qi][0], rows[qi]['golds']) for qi, a in zip(ix, an)]
                hp.append(f"{g}: chains found {has:.2f}, right answer among them {cov:.2f} | answered {mean(an):.2f}" + (f", RIGHT {mean(ok):.2f}, WRONG {mean([a and not o for a, o in zip(an, ok)]):.2f}" if g not in ('UNREAD', 'FRESH') else ' (unfounded)'))
            print(f"  [REAL-TEXT SYSTEM EVALUATION, TWO HOPS IN CONTEXT | visit {vis + 1}] kra122 (no rule, no labels): sentences holding A -> the other names in them -> "
                  f"sentences holding those -> the trunk reads the answer with both in context; answered on its own confidence above 95% of FRESH ({t2 if t2 is None else round(t2, 3)}) || "
                  + "search: name reader {byn}, questions with a sentence holding A {rows}, first sentences {s1}, bridge names {bridges}, second sentences {s2}, readings {read} (empty {empty}){e} | e.g. {x} || ".format(e=(', error ' + R['HD']['err']) if R['HD']['err'] else '', x=' ; '.join(f"...{a!r} -> {o!r} (lp {l})" for a, o, l in R['HD']['ex']), **{k: v for k, v in R['HD'].items() if k not in ('err', 'ex')})
                  + " || ".join(hp), flush=True)
        except Exception as e_: print(f"  [REAL-TEXT SYSTEM EVALUATION, TWO HOPS IN CONTEXT | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    T2 = [r for r in rows if r['grp'] == 'TWO-STEP']                            # STEP BY STEP WITH THE GOLD RULE (diagnostic: the rule is given)
    if T2:
        try:
            R1 = system([dict(A=r['A'], r=r['r1'], sl=r['sl']) for r in T2])
            R2 = system([dict(A=(R1['pick'][i] or '?'), r=r['r2'], sl=r['sl']) for i, r in enumerate(T2)])
            h1 = [rt_right(R1['pick'][i] or '', [r['B']]) for i, r in enumerate(T2)]; bl = [min(R1['best'][i], R2['best'][i]) for i in range(len(T2))]
            ch = [rt_right(R2['pick'][i] or '', r['golds']) for i, r in enumerate(T2)]
            cv1 = [any(rt_right(c, [r['B']]) for c in R1['SUP'][i]) for i, r in enumerate(T2)]
            def stp(t_):
                a = [b >= t_ for b in bl]
                return f"answered {mean(a):.2f}, RIGHT {mean([x and y for x, y in zip(a, ch)]):.2f}, WRONG {mean([x and not y for x, y in zip(a, ch)]):.2f}"
            print(f"  [REAL-TEXT SYSTEM EVALUATION, TWO STEPS WITH THE GOLD RULE | visit {vis + 1}] diagnostic (the rule r1, r2 is GIVEN): hop 1 'A r1 ' then "
                  f"'<its answer> r2 ', each through the system path; belief = the weaker hop || n {len(T2)}: hop 1 bridge among candidates {mean(cv1):.2f}, picked {mean(h1):.2f} | "
                  f"chain C picked {mean(ch):.2f} (given the right bridge {mean([c for c, h in zip(ch, h1) if h]) if any(h1) else float('nan'):.2f}) | at the FRESH 95% cut: {stp(tau)} | at 90%: {stp(cuts[0][1])}", flush=True)
        except Exception as e_: print(f"  [REAL-TEXT SYSTEM EVALUATION, TWO STEPS WITH THE GOLD RULE | visit {vis + 1}] unavailable: {type(e_).__name__}: {e_}", flush=True)
    if WR:                                                                      # the system's WRITTEN real-text inferences, scored
        nm = G['ent_name']; inv = collections.defaultdict(set)
        for e, n in nm.items(): inv[n].add(e)
        dset = {(str(h), str(t)) for h, t, p in bench_directed()}
        lab = collections.Counter('right' if t is True else 'wrong' if t is False else 'unlabelled' for *_, t in WR)
        def chainok(A, C):                                                     # kra122: label-free CHAIN CHECK - some sentence holds A and a name B, and some
            Ab, Cb = _enc(A), _enc(C); s1 = occ(Ab, 8)                         #   other sentence holds B and C (the name index; no rule, no labels)
            if BYN is None: return None
            for j in s1:
                if Cb in bytes(MB[j]): return True                             #   (or A and C stated together)
                try: bs = [m.group(0) for m in BYN.finditer(bytes(MB[j])) if Ab not in m.group(0) and m.group(0) not in Ab and len(m.group(0)) >= 3][:6]
                except Exception: bs = []
                for bb in bs:
                    if any(Cb in bytes(MB[j2]) for j2 in occ(bb, 6) if j2 != j): return True
            return False
        CK = [(chainok(A, C), t) for A, C, _, t in WR[:400]]
        ck = lambda v: [t for c, t in CK if c is v and t is not None]
        ckl = (f" || CHAIN CHECK (label-free: a stored sentence pair A-B, B-C found by the name index): {len(ck(True))} pass, right by their own labels "
               f"{mean([t is True for t in ck(True)]):.2f} | {len(ck(False))} fail, right {mean([t is True for t in ck(False)]):.2f}") if any(c is not None for c, _ in CK) else ''
        bg = [any((a, c) in dset for a in inv.get(A, ()) for c in inv.get(C, ())) for A, C, _, _ in WR if inv.get(A) and inv.get(C)]
        print(f"  [REAL-TEXT SYSTEM EVALUATION, WRITTEN INFERENCES | visit {vis + 1}] {len(WR)} real-text inferences written by the system (premises store) || "
              f"by their own labels: right {lab['right']}, WRONG {lab['wrong']}, unlabelled {lab['unlabelled']} || both names benchmark entities: {len(bg)}, "
              f"of them a DIRECTED gold relation A -> C {mean(bg):.2f}" + ckl + (f" || e.g. {[f'{A} | {w} | {C}' for A, C, w, _ in WR[:3]]}" if WR else ''), flush=True)
    print(f"  [REAL-TEXT SYSTEM EVALUATION | visit {vis + 1}] {time.time() - t0:.0f}s in all", flush=True)
