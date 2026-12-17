// A finite sentinel lets completely masked rows contribute exactly zero.
const float QSA_MASKED = -3.402823466e38f;

float qsa_softmax_weight(float score, float row_max)
{
    return score == QSA_MASKED ? 0.0f : exp(score - row_max);
}
