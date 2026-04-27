function label = criterion(distance)

nonzeroDistance = distance(distance ~= 0);
n = numel(nonzeroDistance);
if n == 0
    label = false(size(distance));
    return;
end

S = sort(nonzeroDistance);
prefixSum = cumsum(S);
totalSum = prefixSum(end);
k = (1:n)';
prefixMean = prefixSum ./ k;
remainCount = n - k;
suffixMean = inf(n, 1);
validRemain = remainCount > 0;
suffixMean(validRemain) = (totalSum - prefixSum(validRemain)) ./ remainCount(validRemain);

denominator = k .* remainCount / (n * n) .* (prefixMean - suffixMean).^2;
Cri = inf(n, 1);
validCri = validRemain & (denominator > 0) & isfinite(denominator);
Cri(validCri) = prefixMean(validCri) ./ denominator(validCri);

[~, location] = min(Cri);
num_location = S(location);
label = distance <= num_location;
